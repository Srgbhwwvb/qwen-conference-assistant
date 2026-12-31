from inference import failure
import time, re
import json, logging, asyncio
from contracts import Result
from storage import connect
import venue


def result(status, text):
    return Result(status=status, text=text)


def read_turns(db, person, turn):
    return db.execute(
        "SELECT rowid,* FROM turns WHERE person=? AND conversation=? ORDER BY rowid DESC LIMIT 4",
        (person, turn.conversation),
    ).fetchall()


def replay(db, person, turn):
    row = db.execute(
        "SELECT * FROM turns WHERE person=? AND request_id=?", (person, turn.request_id)
    ).fetchone()
    if row:
        return (
            Result.model_validate_json(row["result"])
            if row["question"] == turn.model_dump_json()
            else result("denied", "Идентификатор уже использован.")
        )


class History(list):
    """Dialogue turns plus the public target of the active choice, if any."""

    def __init__(self, items, pending_talk=None):
        super().__init__(items)
        self.pending_talk = pending_talk


def history_item(row):
    """Project only conversation text and public references, never the action token or SVG."""
    question = json.loads(row["question"])["message"]
    answer = json.loads(row["result"])
    text = answer["text"]
    if re.search(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", text + " " + question):
        return "", [], ""
    if answer["status"] == "pending":
        text = "Действие предложено, но не подтверждено. " + (
            answer.get("selection") or ""
        )
    return question[-240:], answer["sources"], text if len(text) <= 900 else text[:650] + "…" + text[-240:]


async def run(person: str, turn, notify, planner, execute) -> Result:
    sent = time.time()
    notify("check")
    with connect() as db:
        cached = replay(db, person, turn)
        if cached:
            return cached
        rows = read_turns(db, person, turn)
        data = venue.talks(db)
        docs = {d["id"]: d["body"] for d in db.execute("SELECT * FROM documents")}
        choice = db.execute(
            "SELECT talk FROM decisions WHERE person=? AND conversation=?",
            (person, turn.conversation),
        ).fetchone()
        history = History((history_item(row) for row in reversed(rows)), choice[0] if choice else None)
        # Keep a public talk reference even after several questions about the rules.
        if not any(i in data for _, ids, _ in history for i in ids):
            for row in db.execute(
                """SELECT json_extract(result,'$.sources') FROM turns
              WHERE person=? AND conversation=? ORDER BY rowid DESC LIMIT 20""",
                (person, turn.conversation),
            ):
                focus = [i for i in json.loads(row[0] or "[]") if i in data]
                if focus:
                    history.insert(0, ("", focus, ""))
                    break
    action, ids = "confirm" if turn.confirm is not None else "deny", []
    if turn.confirm is None:
        try:
            async with asyncio.timeout(80):
                action, ids = await planner(turn.message, history, data, docs, notify)
        except Exception as error:
            logging.warning("Planner failure %s", type(error).__name__)
            fault_message = failure(error)
            action = "fault"
    notify("save")
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        cached = replay(db, person, turn)
        if cached:
            return cached
        current = read_turns(db, person, turn)
        if [r["rowid"] for r in current] != [r["rowid"] for r in rows]:
            answer = result("error", "Диалог изменился. Уточните запрос.")
        elif action == "fault":
            answer = result("error", fault_message)
        else:
            answer = (
                venue.decide(db, person, turn)
                if turn.confirm is not None
                else execute(db, person, turn, action, ids)
            )
        # Only the latest successful turn can carry a live decision.
        if turn.confirm is None and not answer.token and answer.status != "error":
            db.execute(
                "DELETE FROM decisions WHERE person=? AND conversation=?",
                (person, turn.conversation),
            )
        answer = answer.model_copy(update=dict(sent_at=sent, answered_at=time.time()))
        db.execute(
            "INSERT INTO turns VALUES(?,?,?,?,?)",
            (
                person,
                turn.conversation,
                turn.request_id,
                turn.model_dump_json(),
                answer.model_dump_json(),
            ),
        )
        logging.info(
            "action=%s status=%s sources=%s", action, answer.status, answer.sources
        )
        return answer
