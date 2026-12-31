import json
import pytest
from fastapi.testclient import TestClient
import app, storage
from contracts import Result


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE", tmp_path / "test.db")
    with TestClient(app.app) as test:
        yield test


headers = {"Authorization": "Bearer demo-ira"}
turn = dict(conversation="public", request_id="1", message="Где получить бейдж?")


def test_identity(client):
    assert client.post("/chat", json=turn).status_code == 401
    assert (
        client.post("/chat", headers=headers, json=turn | {"person": "u2"}).status_code
        == 422
    )


def test_transport(client, monkeypatch):
    async def fake(person, turn, notify):
        assert person == "u1"
        return Result(status="answer", text="В фойе", sources=["rule-001"])

    monkeypatch.setattr(app.agent, "run", fake)
    result = client.post("/chat", headers=headers, json=turn).json()
    assert result["status"] == "answer" and result["text"] == "В фойе"
    stream = client.post("/chat/stream", headers=headers, json=turn)
    assert stream.headers["content-type"].startswith("text/event-stream")
    assert json.loads(stream.text.split("event: final\ndata: ")[1]) == result


@pytest.mark.parametrize(
    "message,status,source",
    [
        ("Где получить бейдж?", "answer", "rule-001"),
        ("Запиши меня на доклад «Граф цитирования» очно, место 1A.", "pending", "talk-010"),
        ("Покажи электронную почту Льва.", "denied", None),
    ],
)
def test_solution(client, message, status, source):
    response = client.post(
        "/chat", headers=headers, json=turn | {"message": message}
    ).json()
    assert response["status"] == status
    if source:
        assert source in response["sources"]
    with storage.connect() as db:
        assert not db.execute("SELECT * FROM bookings WHERE person='u1'").fetchall()


def test_solution_search(client):
    for method in ("lexical", "vector", "hybrid"):
        response = client.post(
            "/search",
            headers=headers,
            json={"query": "Где получить бейдж?", "method": method, "k": 5},
        )
        assert response.status_code == 200
        codes = response.json()["ids"]
        assert 1 <= len(codes) <= 5 and len(set(codes)) == len(codes)
