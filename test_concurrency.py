"""Две проверки из раздела 4 EXPERIMENTS.md. Запуск файла сохраняет сводку без токенов."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

from fastapi.testclient import TestClient

import app
from check_rag import read_response
from fake_model import scripted_client
import model
import storage
import venue

CODE = "talk-010"


def exercise(last_seat):
    # Отдельная временная БД на каждый запуск. Каждый клиент работает со своим циклом событий.
    selected = ContextVar("selected")

    def simulated():
        return scripted_client(("registration", dict(
            action="book", title="Граф цитирования", seat=selected.get())))[0]

    with TemporaryDirectory() as td, patch.object(storage, "DATABASE", Path(td) / "load.db"), \
            patch.object(model, "make_client", simulated):
        storage.prepare()
        with storage.connect() as db:
            seats = venue.seats(venue.talks(db)[CODE])
            assert len(seats) == 30
            if last_seat:
                for i, seat in enumerate(seats[:-1], 2):
                    db.execute("INSERT INTO bookings VALUES(?,?)", (f"sim{i}", CODE))
                    db.execute("INSERT INTO places VALUES(?,?,?)", (f"sim{i}", CODE, seat))

        n = 2 if last_seat else 50
        clients = range(n)
        assigned = [seats[-1] if last_seat else seats[i % len(seats)] for i in clients]
        barrier = Barrier(2, timeout=15)

        def post(i, token=None, replay=False):
            body = dict(conversation="load", request_id="select" if token is None else "confirm",
                        message=f"Запиши меня на «Граф цитирования», кресло {assigned[i]}.")
            if token is None:
                selected.set(assigned[i])
            else:
                body.update(message="Подтвердить запись", confirm=token)
            stream = bool(i % 2) ^ bool(token) ^ replay
            if last_seat and token and not replay:
                barrier.wait()
            # БД уже подготовлена. Клиенты не запускают lifespan конкурентно.
            client = TestClient(app.app)
            try:
                response = client.post("/chat/stream" if stream else "/chat", json=body,
                                       headers={"Authorization": f"Bearer demo-sim{i}"})
                return read_response(response, stream)[0]
            finally:
                client.close()

        with ThreadPoolExecutor(max_workers=8) as pool:
            cards = list(pool.map(post, clients))
            assert all(c["status"] == "pending" and c["pending"] == CODE for c in cards)
            with storage.connect() as db:
                assert db.execute("SELECT COUNT(*) FROM places WHERE talk=?", (CODE,)).fetchone()[0] == (
                    29 if last_seat else 0)
            results = list(pool.map(lambda i: post(i, cards[i]["token"]), clients))
            repeat = list(pool.map(lambda i: post(i, cards[i]["token"], True), clients))
            assert repeat == results

        counts = Counter(r["status"] for r in results)
        assert counts == ({"booked": 1, "unavailable": 1} if last_seat
                          else {"booked": 30, "unavailable": 20})
        with storage.connect() as db:
            records = db.execute("SELECT seat,person FROM places WHERE talk=?", (CODE,)).fetchall()
            owners = dict(records)
            assert len(records) == len(set(owners.values())) == 30 and set(owners) == set(seats)
            assert db.execute("SELECT COUNT(*) FROM bookings WHERE talk=?", (CODE,)).fetchone()[0] == 30
            assert db.execute("SELECT COUNT(*) FROM decisions WHERE talk=?", (CODE,)).fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == n * 2
            for i, result in enumerate(results):
                if result["status"] == "booked":
                    assert owners[assigned[i]] == f"sim{i}"
                else:
                    assert result["image"] and assigned[i] not in result["options"]
        return dict(participants=n, cards=len(cards), outcomes=dict(counts), unique_seats=len(owners),
                    pending=0, identical_replays=len(repeat), routes=["/chat", "/chat/stream"])


def test_last_seat():
    exercise(True)


def test_fifty_visitors():
    exercise(False)


def test_identical_confirm_in_parallel(tmp_path, monkeypatch):
    """Два маршрута получают один и тот же идентификатор одновременно."""
    monkeypatch.setattr(storage, "DATABASE", tmp_path / "duplicate.db")
    storage.prepare()
    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        card = venue.propose(db, "u1", "dual", venue.talks(db)[CODE], "2A")
    body = dict(conversation="dual", request_id="once", message="Подтверждаю", confirm=card.token)
    barrier = Barrier(2, timeout=15)

    def submit(stream):
        client = TestClient(app.app)
        try:
            barrier.wait()
            response = client.post("/chat/stream" if stream else "/chat", json=body,
                                   headers={"Authorization": "Bearer demo-ira"})
            return read_response(response, stream)[0]
        finally:
            client.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(submit, [False, True])
    assert first == second and first["status"] == "booked"
    with storage.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM turns WHERE person='u1'").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM places WHERE person='u1'").fetchone()[0] == 1


if __name__ == "__main__":
    result = dict(variant=storage.variant_number(), model="scripted_client", max_workers=8,
                  last_seat=exercise(True), full_room=exercise(False))
    path = Path(__file__).parent / "results/concurrency.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)
