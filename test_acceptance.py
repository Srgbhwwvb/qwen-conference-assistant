"""Public checks. No remote model, keys or existing user database required."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

import app, storage, venue


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE", tmp_path / "test.db")
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    with TestClient(app.app) as client:
        yield client


@pytest.mark.parametrize("route", ["/program", "/dialogs", "/history?conversation=a"])
def test_login(api, route):
    assert api.get(route).status_code == 401
    assert (
        api.get(route, headers={"Authorization": "Bearer demo-ira"}).status_code == 200
    )


@pytest.mark.parametrize("key", ["person", "user", "role", "token", "extra"])
def test_request_shape(api, key):
    assert (
        api.post(
            "/chat",
            json={"conversation": "a", "request_id": "x", "message": "Здравствуйте!", key: "test"},
            headers={"Authorization": "Bearer demo-ira"},
        ).status_code
        == 422
    )


@pytest.mark.parametrize("n", range(1, 58))
def test_materials(api, n):
    with storage.connect() as db:
        talk = list(venue.talks(db).values())[n - 1]
        assert talk["abstract"] and len(talk["thesis"].split("\n\n")) >= 3
        assert talk["finish"] > talk["start"]
        assert len(venue.seats(talk)) == talk["capacity"]
        assert bool(talk["online_limit"]) == (talk["format"] != "очно")
        assert bool(talk["address"]) == (talk["format"] != "онлайн")


@pytest.mark.parametrize("number", [1, 2, 3])
def test_last_connection(api, number):
    with storage.connect() as db:
        db.execute("UPDATE details SET online_limit=? WHERE talk='talk-010'", (number,))

    from contracts import Turn

    def select(i):
        with storage.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return venue.propose(
                db, f"sim{i}", "room", venue.talks(db)["talk-010"], "онлайн"
            )

    choices = [select(i) for i in range(6)]
    assert all(c.status == "pending" for c in choices)

    def confirm(i):
        with storage.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return venue.decide(
                db,
                f"sim{i}",
                Turn(
                    conversation="room",
                    message="Да",
                    request_id=str(i),
                    confirm=choices[i].token,
                ),
            ).status

    with ThreadPoolExecutor(4) as pool:
        statuses = list(pool.map(confirm, range(6)))
    assert statuses.count("booked") == number
    assert statuses.count("unavailable") == 6 - number


@pytest.mark.parametrize("seat", ["1A", "2B", "4D", "5F"])
def test_choice_is_not_a_booking(api, seat):
    from contracts import Turn

    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        talk = venue.talks(db)["talk-010"]
        selection = venue.propose(db, "u1", "a", talk, seat)
        assert venue.state(db, talk)[seat] == "free"
        assert venue.propose(db, "u3", "b", talk, seat).status == "pending"
        rejected = venue.decide(
            db,
            "u1",
            Turn(
                conversation="a",
                request_id="no",
                message="Нет",
                choice="release",
                confirm=selection.token,
            ),
        )
        assert rejected.status == "answer" and venue.state(db, talk)[seat] == "free"


def test_personal_schedule(api):
    assert api.get("/me/registrations").status_code == 401

    def schedule(actor):
        response = api.get(
            "/me/registrations", headers={"Authorization": "Bearer demo-" + actor}
        )
        assert response.status_code == 200
        return response.json()

    assert schedule("ira") == []
    assert schedule("staff") == []
    assert [row["id"] for row in schedule("lev")] == ["talk-003"]
    assert [row["id"] for row in schedule("lin")] == ["talk-006"]
