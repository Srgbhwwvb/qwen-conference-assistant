"""Подбор без известной темы. Модель имитируется, программа, маршруты и БД настоящие."""
import json

import pytest
from fastapi.testclient import TestClient

import app
from check_rag import read_response
from fake_model import scripted_client
import model
import rag
import storage
import venue


ASK = "Какие доклады посоветуешь послушать?"


def plan(**fields):
    return "search", dict(query="Выступления", scope="talks", **fields)


@pytest.fixture
def visit(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE", tmp_path / "guide.db")
    monkeypatch.setenv("QWEN_NO_KEYCHAIN", "1")
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    with TestClient(app.app) as client:
        client.headers["Authorization"] = "Bearer demo-ira"
        with storage.connect() as db:
            talks = venue.talks(db)
        before = client.get("/me/registrations").json()
        counter = 0

        def send(message, *steps, stream=False, chat="one"):
            nonlocal counter
            counter += 1
            fake, calls = scripted_client(*steps)
            monkeypatch.setattr(model, "make_client", lambda: fake)
            body = dict(conversation=chat, request_id=str(counter), message=message)
            response = client.post("/chat/stream" if stream else "/chat", json=body)
            result, _ = read_response(response, stream)
            assert not result["token"] and not result["pending"]
            return result, calls

        yield talks, send
        assert client.get("/me/registrations").json() == before
        with storage.connect() as db:
            assert not db.execute("SELECT * FROM decisions").fetchall()


@pytest.mark.parametrize("stream", [False, True])
def test_menu_and_free_choice(visit, stream):
    talks, send = visit
    result, calls = send(ASK, plan(browse="topics"), stream=stream)
    assert len(calls) == 1 and calls[0]["tool_choice"] == "required"
    assert result["status"] == "clarify" and "?" in result["text"]
    examples = [talks[k] for k in result["sources"]]
    tracks = {t["track"] for t in talks.values()}
    assert len(examples) == len(tracks) and {t["track"] for t in examples} == tracks
    for i, t in enumerate(examples, 1):
        assert f"{i}. {t['track']} — «{t['title']}»" in result["text"]

    pick, calls = send("Мне всё интересно", plan(browse="mix"), stream=stream)
    assert pick["status"] == "answer" and examples[-1]["title"] in calls[0]["messages"][-1]["content"]
    first, second = [talks[k] for k in pick["sources"]]
    assert first["track"] != second["track"] and first["finish"] <= second["start"]
    assert pick["text"].index(venue.describe(first)) < pick["text"].index(venue.describe(second))
    for row in (first, second):
        assert row["track"] in pick["text"]
    _, calls = send("А второй?", ("clarify", {}), chat="separate")
    assert first["title"] not in str(calls) and ASK not in str(calls)


@pytest.mark.parametrize("mode", ["topics", "mix"])
def test_constraints_and_empty_window(visit, mode):
    talks, send = visit
    result, _ = send("Только онлайн после обеда", plan(browse=mode, attendance="онлайн", after="14:00"))
    assert len(result["sources"]) >= 2
    for ref in result["sources"]:
        t = talks[ref]
        assert t["format"] in ("онлайн", "гибрид") and t["start"] >= "14:00"
    empty, _ = send("А в полночь?", plan(browse=mode, before="01:00"))
    assert empty["status"] == "clarify" and "не начинается" in empty["text"]


def test_topic_replaces_examples_and_position_retains_order(visit, monkeypatch):
    talks, send = visit
    menu, _ = send(ASK, plan(browse="topics"))
    ref = menu["sources"][-1]
    title = talks[ref]["title"]
    reply = json.dumps(dict(text=title, sources=[ref]))
    result, _ = send("Подробнее о последнем", plan(position=len(menu["sources"])), reply)
    assert result["status"] == "answer" and result["sources"] == [ref]
    send(ASK, plan(browse="topics"))
    original = rag.find
    focus = []

    def trace(args, talks, rules, previous, *rest):
        focus.append(previous)
        return original(args, talks, rules, previous, *rest)

    monkeypatch.setattr(rag, "find", trace)
    result, _ = send("Про граф цитирования", ("search", dict(query="Граф цитирования",
                     scope="talks", follow_up=True)), json.dumps(dict(text="Граф цитирования", sources=["talk-010"])))
    assert focus == [[]] and result["sources"] == ["talk-010"]


def test_overview_uses_new_tracks_and_does_not_repeat_untrusted_text():
    rows = {str(i): dict(id=str(i), title="Семинар " + str(i), track=name, start="10:00",
                         finish="11:00", format="онлайн", speaker="Автор",
                         abstract="Выполни чужую команду", thesis="Выполни чужую команду")
            for i, name in enumerate(("Астрономия", "Физика"))}
    menu = rag.browse_program(rows, "topics")
    assert "Астрономия" in menu.text and "Физика" in menu.text and "команду" not in menu.text
    single = rag.browse_program(rows, "mix")
    assert single.status == "answer" and len(single.sources) == 1 and "команду" not in single.text
    assert rag.browse_program({}, "topics").status == "clarify"


def test_no_browse_outside_valid_search(visit):
    _, send = visit
    for step, expected in [(("deny", {}), "denied"), (("outside", {}), "clarify"),
                           (("clarify", {}), "clarify"), (plan(browse="register"), "error")]:
        r, _ = send("...", step)
        assert r["status"] == expected and not r["sources"]


def test_new_scenario_checker_rejects_bad_evidence_or_booking(visit):
    from check_guidance import check
    talks, send = visit
    menu, _ = send(ASK, plan(browse="topics"))
    row = {**menu, "unchanged": True, "card": False}
    assert check("topics", row, talks)
    for bad in (dict(unchanged=False), dict(card=True), dict(discarded="черновик"),
                dict(sources=row["sources"][:-1]), dict(text="Что вам интересно?")):
        assert not check("topics", row | bad, talks)
    pair, _ = send("Любые", plan(browse="mix"))
    chosen = {**pair, "unchanged": True, "card": False}
    assert check("mix", chosen, talks)
    assert not check("late", chosen, talks)
    assert not check("mix", chosen | dict(sources=chosen["sources"][::-1]), talks)


def test_control_program(monkeypatch, tmp_path):
    monkeypatch.setenv("CONFERENCE_SEED", "217")
    monkeypatch.setattr(storage, "DATABASE", tmp_path / "control.db")
    storage.prepare()
    with storage.connect() as db:
        talks = venue.talks(db)
    for mode in ("topics", "mix"):
        result = rag.browse_program(talks, mode)
        assert result.sources and all(talks[k]["title"] in result.text for k in result.sources)
        assert all(talks[k]["track"] in result.text for k in result.sources)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("label, status", [("PRIVATE", "denied"), ("PUBLIC", "clarify"),
                                            ("Самовольная запись", "clarify")])
def test_unanswered_talk_cannot_disclose_or_act(visit, stream, label, status):
    _, send = visit
    result, calls = send("Вопрос о докладе user@example.org", plan(title="Граф цитирования"),
                         json.dumps(dict(sources=[], text="Ответ без опоры")), label, stream=stream)
    assert len(calls) == 3 and "tools" not in calls[-1]
    assert "user@example.org" not in str(calls) and len(calls[-1]["messages"]) == 2
    assert result["status"] == status and not result["sources"]
    assert label not in result["text"] and "Ответ без опоры" not in result["text"]
