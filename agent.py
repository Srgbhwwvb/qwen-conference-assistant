"""Replace planner and execute. Run preserves the common transaction boundary."""

from contracts import Turn, Result
import engine


async def planner(message, history, talks, docs, notify):
    notify("echo")
    return "echo", []


def execute(db, person, turn, action, ids):
    return Result(status="answer", text=turn.message)


async def run(person: str, turn: Turn, notify):
    return await engine.run(person, turn, notify, planner, execute)


def rank_sources(request, talks, rules):
    """Return up to request.k distinct source IDs ordered by relevance."""
    return None
