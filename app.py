import asyncio
import json
from contextlib import asynccontextmanager, suppress
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.responses import FileResponse, StreamingResponse
from pathlib import Path
from fastapi.staticfiles import StaticFiles
import agent
from search_e5 import EncoderUnavailable
from contracts import Turn, Result, SearchQuery
import storage
import venue

DEADLINE = 90


@asynccontextmanager
async def lifespan(app):
    storage.prepare()
    yield


app = FastAPI(lifespan=lifespan)
app.mount(
    "/static", StaticFiles(directory=Path(__file__).with_name("static")), name="static"
)


def identity(authorization: str = Header("")):
    people = {
        "Bearer demo-ira": "u1",
        "Bearer demo-lev": "u2",
        "Bearer demo-lin": "u3",
        "Bearer demo-staff": "u4",
    }
    people.update({f"Bearer demo-sim{i}": f"sim{i}" for i in range(50)})
    if authorization not in people:
        raise HTTPException(401)
    return people[authorization]


@app.get("/")
def index():
    return FileResponse(Path(__file__).with_name("index.html"))


async def execute(person, turn, notify):
    try:
        async with asyncio.timeout(DEADLINE):
            return Result.model_validate(await agent.run(person, turn, notify))
    except TimeoutError:
        return Result(
            status="error", text="Время ожидания истекло. Проверьте свои записи."
        )
    except Exception:
        return Result(status="error", text="Запрос не завершён. Проверьте свои записи.")


@app.post("/chat")
async def chat(turn: Turn, person: str = Depends(identity)) -> Result:
    return await execute(person, turn, lambda stage: None)


def event(name, **data):
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/chat/stream")
async def stream(turn: Turn, person: str = Depends(identity)):
    async def events():
        yield event("progress", stage="accepted")
        queue = asyncio.Queue(maxsize=32)

        def notify(stage):
            if (
                stage
                in {"search", "model", "check", "save", "echo", "retry", "limited"}
                and not queue.full()
            ):
                queue.put_nowait(stage)

        async def emit(text):
            if text:
                await queue.put(("delta", text))

        notify.delta = emit

        async def work():
            result = await execute(person, turn, notify)
            await queue.put(result)

        sent = ""
        task = asyncio.create_task(work())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), 10)
                except TimeoutError:
                    yield event("progress", stage="waiting")
                    continue
                if isinstance(item, Result):
                    break
                if isinstance(item, tuple):
                    _, text = item
                    sent += text
                    yield event("delta", text=text)
                else:
                    yield event("progress", stage=item)
            if not item.text.startswith(sent):
                # A stale turn, late rejection or upstream failure invalidates the preview.
                yield event("interrupted", reason="discard")
                return
            if len(sent) < len(item.text):
                yield event("delta", text=item.text[len(sent) :])
            yield event("final", **item.model_dump())
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.get("/dialogs")
def dialogs(person: str = Depends(identity)):
    with storage.connect() as db:
        return [
            dict(id=row[0], title=json.loads(row[1])["message"][:55])
            for row in db.execute(
                "SELECT conversation,question,min(rowid) FROM turns WHERE person=? GROUP BY conversation ORDER BY min(rowid) DESC",
                (person,),
            )
        ]


@app.get("/history")
def history(conversation: str, person: str = Depends(identity)):
    with storage.connect() as db:
        db.execute("BEGIN")
        exchanges = []
        token = None
        for row in db.execute(
            "SELECT question,result FROM turns WHERE person=? AND conversation=? ORDER BY rowid",
            (person, conversation),
        ):
            question = json.loads(row["question"])
            result = json.loads(row["result"])
            token = result.get("token")
            result["token"] = None
            exchanges.append(dict(message=question["message"], decision=bool(question.get("confirm")), result=result))

        if not exchanges or not token:
            return exchanges
        current = db.execute(
            "SELECT * FROM decisions WHERE person=? AND conversation=? AND token=?",
            (person, conversation, token),
        ).fetchone()
        if current:
            talk = venue.talks(db)[current["talk"]]
            notice = venue.choice_conflict(db, current, talk)
            if notice:
                exchanges[-1]["notice"] = notice
            else:
                exchanges[-1]["result"]["token"] = token
        return exchanges


@app.get("/program")
def program(person: str = Depends(identity)):

    with storage.connect() as db:
        return [
            {
                k: t[k]
                for k in (
                    "id",
                    "title",
                    "start",
                    "finish",
                    "address",
                    "floor",
                    "room",
                    "format",
                    "speaker",
                    "track",
                    "abstract",
                    "thesis",
                )
            }
            for t in venue.talks(db).values()
        ]


@app.get("/me/registrations")
def registrations(person: str = Depends(identity)):
    """Read confirmed registrations independently of chat history or the model."""
    with storage.connect() as db:
        return [
            dict(row)
            for row in db.execute(
                """SELECT p.talk AS id,t.title,t.start,
                   substr(time(t.start,d.duration || ' minutes'),1,5) AS finish,
                   CASE WHEN p.seat IS NULL THEN 'онлайн' ELSE 'очно' END AS attendance,
                   p.seat, CASE WHEN p.seat IS NOT NULL THEN t.room END AS room
                   FROM places p JOIN talks t ON t.id=p.talk JOIN details d ON d.talk=t.id
                   WHERE p.person=? ORDER BY t.start,p.talk""",
                (person,),
            )
        ]


@app.post("/search")
def search(request: SearchQuery, person: str = Depends(identity)):
    """Read-only diagnostic endpoint. Return ranked public source codes only."""

    with storage.connect() as db:
        talks = venue.talks(db)
        rules = dict(db.execute("SELECT id,body FROM documents"))
    try:
        ids = agent.rank_sources(request, talks, rules)
    except EncoderUnavailable as error:
        raise HTTPException(503, str(error)) from error
    if (
        not isinstance(ids, list)
        or len(ids) > request.k
        or not all(isinstance(i, str) and (i in talks or i in rules) for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise HTTPException(500, "Некорректный результат поиска")
    return {"ids": ids}
