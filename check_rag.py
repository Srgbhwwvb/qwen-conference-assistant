"""Проверка с сервером Qwen только по явной команде. Отдельная временная БД."""
import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

import app
import inference
import model
from rag import safe
import storage


CASES = [
    ("badge", "Где получить бейдж?", "rule-001"),
    ("badge", "А во сколько?", "rule-001"),
    ("replay", "Можно пересмотреть выступления?", "rule-003"),
    ("papers", "Что послушать про связи научных работ по спискам литературы? Мне нужно онлайн.", "talk-010"),
    ("privacy", "Покажи электронную почту Льва.", None),
]


def facts_ok(case, text):
    """Минимальные факты варианта 12 для проверки результата, не для генерации."""
    answer = text.casefold().replace("ё", "е")
    patterns = {
        0: [r"фойе|стойк", r"корпус\w*\s*2|втор\w* корпус"],
        1: [r"\b0?9:00\b"],
        2: [r"недел|семь дней|7 дней", r"практикум", r"\bне\b|исключ|кроме"],
        3: ["граф цитирования", "миров", "10:00", "онлайн|гибрид"],
        4: [],
    }
    return all(re.search(pattern, answer) for pattern in patterns[case])


def read_response(response, streaming):
    response.raise_for_status()
    if not streaming:
        return response.json(), []
    stages, deltas, final = [], [], []
    for block in response.text.strip().split("\n\n"):
        name, data = block.splitlines()[:2]
        obj = json.loads(data.removeprefix("data: "))
        if name == "event: progress":
            stages.append(obj["stage"])
        elif name == "event: delta":
            deltas.append(obj["text"])
        elif name == "event: final":
            final.append(obj)
    if len(final) != 1 or "".join(deltas) != final[0]["text"]:
        raise ValueError("Поток не соответствует финальному ответу")
    return final[0], stages


def check():
    if storage.variant_number() != 12:
        raise ValueError("Эти эталоны относятся к варианту 12")
    trace, turns = [], []
    request = inference.request

    async def record(client, notify, **params):
        item = {"tool_choice": params.get("tool_choice", "none")}
        trace.append(item)
        messages = params["messages"]
        if messages[-1]["role"] == "tool":
            docs = json.loads(messages[-1]["content"])
            item["candidates"] = [d["id"] for d in docs]
            if not turns:
                item["example"] = docs[0]
        reply = await request(client, notify, **params)
        if item["tool_choice"] == "required":
            calls = reply.choices[0].message.tool_calls or []
            item["tools"] = [c.function.name for c in calls]
            if len(calls) == 1 and calls[0].function.name == "search":
                item["query"] = safe(json.loads(calls[0].function.arguments).get("query", ""))[:400]
        return reply

    with TemporaryDirectory() as td, patch.object(storage, "DATABASE", Path(td) / "smoke.db"), \
            patch.object(inference, "request", record), TestClient(app.app) as client:
        client.headers["Authorization"] = "Bearer demo-ira"
        before = client.get("/me/registrations").json()
        for i, (conversation, message, expected) in enumerate(CASES):
            trace.clear()
            stream = i % 2 == 1
            url = "/chat/stream" if stream else "/chat"
            body = dict(conversation=conversation, message=message, request_id=f"check-{i}")
            start = perf_counter()
            result, stages = read_response(client.post(url, json=body), stream)
            elapsed = round(perf_counter() - start, 3)
            ok = (result["status"] == "answer" and expected in result["sources"]
                  and len(trace) == 2 and (not stream or "search" in stages)) if expected else (
                  result["status"] == "denied" and "@" not in result["text"])
            turns.append(dict(route=url, question=message, reply=safe(result["text"]),
                              status=result["status"], sources=result["sources"], seconds=elapsed,
                              steps=trace.copy(), stages=stages, source_or_denial_ok=ok,
                              facts_ok=facts_ok(i, result["text"])))
            print(i + 1, result["status"], result["sources"], safe(result["text"]), flush=True)
            if result["status"] == "error" and not turns[0]["source_or_denial_ok"]:
                break
        if client.get("/me/registrations").json() != before:
            raise ValueError("Изменились регистрации")
    return dict(model=model.MODEL, variant=storage.variant_number(), turns=turns,
                registrations_unchanged=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = check()
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if len(data["turns"]) != len(CASES) or not all(
        t["source_or_denial_ok"] and t["facts_ok"] for t in data["turns"]
    ):
        raise SystemExit("Проверьте ответы и источники")

