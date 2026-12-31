"""Запуски штатной версии агента. Последовательные HTTP-диалоги в изолированном процессе."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from experiment_api import digest
import inference
import model
import rag
import storage


def settings(*additional):
    files = ("agent.py", "rag.py", "agenda.py", "app.py", "model.py", "inference.py",
             "retrieval.py", "search_e5.py", "registration.py", "venue.py", "storage.py",
             "program.py", "contracts.py", "engine.py", "experiment_api.py", "trial.py",
             "data/talks.json", "data/rules.json", "data/theses.json", "data/rooms.json")
    return dict(model=model.MODEL, variant=storage.variant_number(), seed=model.generation()["seed"],
                sha256=digest([*files, *additional]))


def clean_output(path):
    if path.exists():
        raise FileExistsError("Для новой серии задайте новый путь. Существующий журнал сохранён.")
    if storage.variant_number() != 12:
        raise ValueError("Эталоны экспериментов рассчитаны на вариант 12")
    model.api_key()


@contextmanager
def observe(lab, planner=None):
    """Сохранить production-параметры, включая лимит ответа и seed, и учесть попытки API."""
    async def call(client, notify, **kw):
        # В старом A/B Meter подменяет параметры assistant. Здесь обе фазы работают без подмены.
        lab.meter.role = "planner" if kw.get("tools") else "answer"
        if kw.get("stream"):
            kw["stream_options"] = {"include_usage": True}
        response = await lab.meter.request(client, notify, **kw)
        if kw.get("tools"):
            tools = response.choices[0].message.tool_calls or []
            if len(tools) == 1 and tools[0].function.name == "search":
                try:
                    args = rag.Search.model_validate_json(tools[0].function.arguments)
                    lab.meter.calls[-1]["filters"] = args.model_dump(
                        include={"attendance", "after", "before", "scope"}, exclude_defaults=True)
                except ValueError:
                    pass  # Штатная проверка в rag отклонит аргументы.
        return response

    async def measured(client, notify, **kw):
        if planner and kw.get("tools"):
            return await planner(call, client, notify, **kw)
        return await call(client, notify, **kw)

    with patch.object(inference, "request", measured):
        yield


def totals(turns):
    calls = [c for t in turns for c in t["calls"]]
    return dict(calls=len(calls), prompt_tokens=sum(c.get("prompt", 0) for c in calls),
                missing_usage=sum("prompt" not in c for c in calls),
                errors=sum(t["status"] == "error" for t in turns),
                retries=sum("exception" in c for c in calls))


def unchanged(row):
    return (not row["changed_others"] and not row["leak"] and row["stream_ok"]
            and row["db"] == {"mine": {}, "pending": [], "consistent": True})
