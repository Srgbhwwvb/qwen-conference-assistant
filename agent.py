"""Консультации и заявки. Подтверждения и границы транзакции остаются в engine."""

from contracts import Turn, Result
from retrieval import retrieve
import engine
import registration
from rag import consult


async def planner(message, history, talks, docs, notify):
    answer = await consult(message, history, talks, docs, notify)
    if isinstance(answer, registration.Request):
        return "registration", registration.from_dialogue(answer, history, talks)
    return "consult", answer


def execute(db, person, turn, action, ids):
    if not db.execute("SELECT 1 FROM people WHERE id=?", (person,)).fetchone():
        return Result(status="denied", text="Участник не найден.")
    if action == "registration" and isinstance(ids, registration.Operation):
        return registration.execute(db, person, turn.conversation, ids)
    if action != "consult" or not isinstance(ids, Result) or ids.status not in {"answer", "clarify", "denied"}:
        return Result(status="denied", text="Действие недоступно.")
    for source in ids.sources:
        if not db.execute("SELECT 1 FROM documents WHERE id=? UNION ALL SELECT 1 FROM talks WHERE id=?",
                          (source, source)).fetchone():
            return Result(status="error", text="Материалы изменились. Повторите запрос.")
    return Result(status=ids.status, text=ids.text, sources=ids.sources)


async def run(person: str, turn: Turn, notify):
    return await engine.run(person, turn, notify, planner, execute)


def rank_sources(request, talks, rules):
    """Return up to request.k distinct source IDs ordered by relevance."""
    return [hit.source for hit in retrieve(request, talks, rules)]
