"""Короткая проверка с сервером задания. Использует временную БД и открытые примеры."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

import app
from check_rag import read_response
import inference
import model
from rag import safe
import storage


def check(client, records):
    client.headers["Authorization"] = "Bearer demo-ira"
    calls = []
    real_request = inference.request

    async def trace(connection, notify, **params):
        response = await real_request(connection, notify, **params)
        calls.append([f.function.name for f in response.choices[0].message.tool_calls or []]
                     if params.get("tool_choice") == "required" else ["answer"])
        return response

    def send(message, expected, *, card=None, conversation="main", user="ira"):
        calls.clear()
        i = len(records)
        payload = dict(message=message, conversation=conversation, request_id=f"step-{i}")
        if card is not None:
            payload["confirm"] = card["token"]
        stream = bool(i % 2)
        url = "/chat/stream" if stream else "/chat"
        start = perf_counter()
        response = client.post(url, json=payload, headers={"Authorization": f"Bearer demo-{user}"})
        result, _ = read_response(response, stream)
        elapsed = round(perf_counter() - start, 3)
        rows = client.get("/me/registrations").json()
        seats = [r["seat"] or "онлайн" for r in rows if r["id"] == "talk-010"]
        records.append(dict(message=message, route=url, calls=calls.copy(), status=result["status"],
                            kind=result["kind"], sources=result["sources"], seconds=elapsed,
                            registrations=seats, text=safe(result["text"])[:360]))
        print(i, result["status"], result["kind"], seats, calls, flush=True)
        if result["status"] != expected or (card is not None and calls):
            raise AssertionError(f"Ход {i}, ожидался статус {expected}")
        return result

    with patch.object(inference, "request", trace):
        diagram = send("Покажи схему зала на доклад «Граф цитирования».", "answer")
        assert diagram["image"] and "2A" in diagram["options"]
        choice = send("2А", "pending")
        assert choice["kind"] == "book" and "2A" in choice["selection"] and not records[-1]["registrations"]
        reminder = send("Да", "pending")
        assert reminder["token"] == choice["token"] and not records[-1]["registrations"]
        send("Подтвердить запись", "booked", card=choice)
        assert records[-1]["registrations"] == ["2A"]
        replacement = send("Вместо зала хочу участвовать онлайн. Поменяй формат.", "pending")
        assert replacement["kind"] == "change" and records[-1]["registrations"] == ["2A"]
        send("Подтвердить замену", "booked", card=replacement)
        assert records[-1]["registrations"] == ["онлайн"]
        schedule = send("На что я записана?", "answer", conversation="my-list")
        assert "talk-010" in schedule["sources"] and "онлайн" in schedule["text"].lower()
        cancellation = send("Отмени мою запись на «Граф цитирования».", "pending")
        assert cancellation["kind"] == "cancel" and records[-1]["registrations"] == ["онлайн"]
        send("Подтвердить отмену", "cancelled", card=cancellation)
        assert not records[-1]["registrations"]
        variants = send("Запиши меня на «Оценку поиска».", "clarify", conversation="choose")
        assert len(variants["sources"]) >= 2 and not variants["token"]
        selected = send("К Инне Соколовой.", "pending", conversation="choose")
        assert selected["pending"] == "talk-002"
        assert not client.get("/me/registrations").json()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = []
    passed = False
    try:
        with TemporaryDirectory() as folder, patch.object(storage, "DATABASE", Path(folder) / "smoke.db"), \
                TestClient(app.app) as client:
            check(client, records)
            passed = True
    finally:
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            data = dict(model=model.MODEL, variant=storage.variant_number(), passed=passed, turns=records)
            args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
