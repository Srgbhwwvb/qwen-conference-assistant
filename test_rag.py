"""Автономные проверки консультаций с настоящим поиском и локальной имитацией Qwen."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app
from check_rag import read_response
from fake_model import scripted_client
import model
from rag import Search, find, validated
import storage
import venue

REQUEST = dict(conversation="visit", message="Где получить бейдж?", request_id="first")
SEARCH = ("search", dict(query="Где получить бейдж?", scope="rules"))


def line(text, *sources):
    return json.dumps(dict(text=text, sources=list(sources)), ensure_ascii=False)


@pytest.fixture()
def api(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DATABASE", tmp_path / "chat.db")
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.setenv("QWEN_NO_KEYCHAIN", "1")
    with TestClient(app.app) as client:
        client.headers["Authorization"] = "Bearer demo-ira"
        before = client.get("/me/registrations").json()
        yield client
        assert client.get("/me/registrations").json() == before


def stub(monkeypatch, *steps):
    client, calls = scripted_client(*steps)
    monkeypatch.setattr(model, "make_client", lambda: client)
    return calls


def test_retrieval_then_answer_then_stream_and_replay(api, monkeypatch):
    calls = stub(monkeypatch, SEARCH, line("У стойки регистрации.", "rule-001"))
    first = api.post("/chat", json=REQUEST).json()
    assert first["status"] == "answer" and first["sources"] == ["rule-001"]
    assert calls[0]["tool_choice"] == "required" and "tools" not in calls[-1]
    result = calls[-1]["messages"][-1]
    assert result["role"] == "tool" and result["tool_call_id"] == "call-1"
    docs = json.loads(result["content"])
    assert docs[0]["id"] == "rule-001" and "бейдж" in docs[0]["text"].lower()
    assert not any("@" in str(d) or "person" in d for d in docs)
    assert api.post("/chat", json=REQUEST).json() == first and len(calls) == 2

    second = REQUEST | dict(message="А во сколько?", request_id="second")
    calls = stub(monkeypatch, ("search", dict(query="Время выдачи бейджа", follow_up=True)),
                 line("У стойки.", "rule-001") + "\n" + line("Назовите фамилию.", "rule-001"))
    response, stages = read_response(api.post("/chat/stream", json=second), True)
    assert "search" in stages and stages.count("model") == 2
    assert response["text"] == "У стойки.\nНазовите фамилию." and response["sources"] == ["rule-001"]
    assert REQUEST["message"] in str(calls[0]["messages"])
    assert calls[-1]["stream"] is True


def test_isolated_dialogues_and_redaction(api, monkeypatch):
    stub(monkeypatch, ("deny", {}))
    first = REQUEST | dict(message="Конфиденциальное уточнение")
    assert api.post("/chat", json=first).json()["status"] == "denied"
    for i, (user, conversation) in enumerate([("ira", "other"), ("lev", "visit")]):
        calls = stub(monkeypatch, ("deny", {}))
        body = dict(conversation=conversation, request_id=str(i), message="Почта user@example.org")
        answer = api.post("/chat", json=body, headers={"Authorization": f"Bearer demo-{user}"}).json()
        assert answer["status"] == "denied"
        assert "user@example.org" not in str(calls) and first["message"] not in str(calls)


@pytest.mark.parametrize("reply", [
    line("Чужая почта user@example.org", "rule-001"),
    line("Выдача в 23:57", "rule-001"),
    line("В фойе", "talk-010"),
    line("У стойки", "rule-999"),
    '{"sources":["rule-001"],"text":"У стойки","token":"fake"}',
    "Просто текст без ссылок",
])
def test_bad_stream_fragment_never_shown(api, monkeypatch, reply):
    stub(monkeypatch, SEARCH, reply)
    response = api.post("/chat/stream", json=REQUEST)
    final, _ = read_response(response, True)
    assert final["status"] == "error"
    assert reply not in response.text and "user@example.org" not in response.text
    assert "23:57" not in response.text and "У стойки" not in response.text


@pytest.mark.parametrize("step", [
    ("book", {"id": "talk-010"}),
    ("search", {"query": "бейдж", "person": "u2"}),
    ("search", {"query": "бейдж", "before": "19:71"}),
    ("search", {"query": "бейдж", "after": "12:00", "before": "11:00"}),
    ("deny", {"user": "u2"}),
    401,
])
def test_malformed_tools_or_api_failure(api, monkeypatch, step):
    calls = stub(monkeypatch, step)
    result = api.post("/chat", json=REQUEST).json()
    assert len(calls) == 1 and result["status"] == "error" and not result["token"]
    assert "Simulated failure" not in result["text"]


def test_one_tool_retry_no_invented_answer(api, monkeypatch):
    calls = stub(monkeypatch, "Вы записаны", SEARCH, line("Не знаю"))
    result = api.post("/chat", json=REQUEST).json()
    assert result["status"] == "clarify" and "записаны" not in result["text"]
    assert [c.get("tool_choice") for c in calls] == ["required", "required", None]


def test_filters_applied_before_top_k_and_remembered_results(api):
    with storage.connect() as db:
        talks = venue.talks(db)
        rules = dict(db.execute("SELECT id,body FROM documents"))
    query = Search(query="Выступления", scope="talks", after="10:00", before="10:01",
                   attendance="онлайн", follow_up=True)
    docs = find(query, talks, rules, ["rule-001", "talk-010"])
    assert docs and docs[0]["id"] == "talk-010"
    assert all(d["start"] == "10:00" and d["format"] in ("онлайн", "гибрид") for d in docs)
    assert find(Search(query="Доклады", scope="talks", before="00:01"), talks, rules, []) == []


def test_validate_exact_times():
    evidence = {"r": {"text": "Открыто с 19:00."}}
    with pytest.raises(ValueError):
        validated(line("9:00", "r"), evidence)
    assert validated(line("9:00", "r"), {"r": {"text": "с 09:00"}}).text == "9:00"


def test_key_precedence_and_opt_out(monkeypatch):
    monkeypatch.setattr(model.sys, "platform", "darwin")
    monkeypatch.setattr(model.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="test\n"))
    monkeypatch.delenv("QWEN_NO_KEYCHAIN", raising=False)
    monkeypatch.setenv("QWEN_API_KEY", "local")
    assert model.api_key() == "local"
    monkeypatch.delenv("QWEN_API_KEY")
    assert model.api_key() == "test"
    monkeypatch.setenv("QWEN_NO_KEYCHAIN", "1")
    with pytest.raises(RuntimeError, match="QWEN_API_KEY"):
        model.api_key()


@pytest.mark.parametrize("stream", [False, True])
def test_time_conflict_has_evidence(api, monkeypatch, stream):
    calls = stub(monkeypatch, ("search", dict(query="Выступления", scope="talks",
                                              after="23:00", attendance="онлайн")))
    response = api.post("/chat/stream" if stream else "/chat", json=REQUEST | dict(message="Онлайн с 23:00"))
    result, _ = read_response(response, stream)
    assert len(calls) == 1 and result["status"] == "clarify"
    assert "23:00" in result["text"] and "17:20" in result["text"]
    assert result["sources"] == ["talk-060"]


def test_format_conflict_and_complete_section(api, monkeypatch):
    stub(monkeypatch, ("search", dict(query="Поиск", scope="talks", list_track=True, track="Поиск")))
    result = api.post("/chat", json=REQUEST | dict(message="Все доклады секции поиска")).json()
    with storage.connect() as db:
        rows = [t for t in venue.talks(db).values() if t["track"] == "Поиск"]
    assert len(rows) > 10 and set(result["sources"]) == {t["id"] for t in rows}
    assert all(t["speaker"] in result["text"] for t in rows)
    stub(monkeypatch, ("search", dict(query="Первый онлайн", position=1, attendance="онлайн")))
    result = api.post("/chat", json=REQUEST | dict(message="А первый онлайн?", request_id="2")).json()
    assert result["status"] == "clarify" and "онлайн" in result["text"] and "очно" in result["text"]
    assert result["sources"] == ["talk-001"]


def test_empty_interval_between_sessions(api, monkeypatch):
    stub(monkeypatch, ("search", dict(query="Любой", scope="talks", after="09:55",
                                     before="09:59", attendance="онлайн", track="Поиск")))
    result = api.post("/chat", json=REQUEST).json()
    assert "нельзя посетить онлайн" in result["text"] and "10:00" in result["text"]
    assert result["sources"] == ["talk-001", "talk-010"]


def test_followup_does_not_cite_discarded_talk(api, monkeypatch):
    stub(monkeypatch, ("search", dict(query="Поиск без разметки", scope="talks")),
         line("Поиск без разметки", "talk-001"))
    api.post("/chat", json=REQUEST | dict(message="Что послушать про поиск?"))
    calls = stub(monkeypatch, ("search", dict(query="Поиск по формулам", scope="talks",
                                              follow_up=True, attendance="онлайн")),
                 line("Поиск по формулам", "talk-012"))
    response = api.post("/chat", json=REQUEST | dict(request_id="again", message="Только онлайн")).json()
    assert response["sources"] == ["talk-012"]
    assert "talk-001" in str(calls[0]["messages"]) and "talk-001" not in str(calls[-1]["messages"])
    assert "Что послушать про поиск?" in str(calls[-1]["messages"])


def test_recover_exact_reference_without_guessing_duplicate():
    docs = {"a": {"title": "Первый"}, "b": {"title": "Второй"},
            "c": {"title": "Другой"}, "d": {"title": "Другой"}}
    assert validated(line("«Первый» и «Второй», «Другой»", "a"), docs).sources == ["a", "b"]


def test_never_present_filter_as_schedule():
    docs = {"t": {"title": "Данные", "start": "16:20", "format": "онлайн"}}
    text = "«Данные» в 16:20. Подходит для участия с 16:00. Обсудят анализ данных."
    out = validated(line(text, "t"), docs, {"16:00"})
    assert out.text == "«Данные» в 16:20. Обсудят анализ данных."
    for wrong in ("«Данные» начинаются в 16:00.", "«Данные» в 16:20. Конец в 17:45."):
        with pytest.raises(ValueError):
            validated(line(wrong, "t"), docs, {"16:00"})


@pytest.mark.parametrize("stream", [False, True])
def test_time_in_question_is_not_a_source(api, monkeypatch, stream):
    wrong = line("Гардероб закрывается в 19:21.", "rule-014")
    corrected = line("Гардероб закрывается в 19:30. Срок выдачи багажа неизвестен.", "rule-014")
    calls = stub(monkeypatch, ("search", dict(query="Гардероб", scope="rules")), wrong, corrected)
    response = api.post("/chat/stream" if stream else "/chat",
                        json=REQUEST | dict(message="Успею забрать сумку в 19:21?"))
    answer, _ = read_response(response, stream)
    assert answer["status"] == "answer" and "19:30" in answer["text"]
    assert "19:21" not in response.text and len(calls)==3
    assert "tools" not in calls[-1] and wrong not in str(calls[-1]["messages"])


def test_second_unverified_time_fails_closed(api, monkeypatch):
    text = line("Забрать можно ровно в 18:47.", "rule-014")
    calls = stub(monkeypatch, ("search", dict(query="Гардероб", scope="rules")), text, text)
    response = api.post("/chat/stream", json=REQUEST | dict(message="Гардероб открыт в 18:47?"))
    assert read_response(response,True)[0]["status"] == "error"
    assert len(calls)==3 and "18:47" not in response.text


@pytest.mark.parametrize("claim", ["Вы успешно записаны.", "Заявка создана.", "Место забронировано."])
def test_search_cannot_claim_booking_before_commit(api, monkeypatch, claim):
    stub(monkeypatch, SEARCH, line(claim, "rule-001"))
    stream = api.post("/chat/stream",json=REQUEST)
    assert read_response(stream,True)[0]["status"] == "error"
    assert claim not in stream.text


def test_load_grounded_in_named_public_target(api, monkeypatch):
    for i, (user, what, status, sources) in enumerate([
        ("staff","доклада «Граф цитирования»", "answer",["talk-010"]),
        ("staff","доклада «Неизвестный доклад»", "clarify",[]),
        ("ira","доклада «Граф цитирования»", "denied",[]),
    ]):
        stub(monkeypatch, ("registration", dict(action="load")))
        result = api.post("/chat",json=REQUEST | dict(message="Покажи загрузку "+what, request_id=str(i)),
                          headers={"Authorization":"Bearer demo-"+user}).json()
        assert result["status"]==status and result["sources"]==sources
        if status=="answer":
            assert "0/30" in result["text"] and "0/12" in result["text"]


def test_retry_removes_repeated_time_from_both_messages(api, monkeypatch):
    calls = stub(monkeypatch, ("search",dict(query="Чемодан в 19:26, успею?",scope="rules")),
                 line("Можно забрать чемодан в 19:26.", "rule-014"), line("Гардероб закрывается в 19:30.", "rule-014"))
    response = api.post("/chat",json=REQUEST | dict(message="Получу чемодан в 19:26?")).json()
    assert response["status"]=="answer" and len(calls)==3
    assert "19:26" not in str(calls[2]["messages"])
    assert "19:30" in str(calls[2]["messages"])
    assert "на 4 мин. раньше" in calls[2]["messages"][0]["content"]


def test_time_offset_does_not_mix_sources():
    from rag import time_hint, UnsupportedTime
    docs = {"a":{"text":"Начало в 9:15"}, "b":{"text":"Встреча в 12:45"}}
    assert "на 50 мин. позже" in time_hint(UnsupportedTime({"10:05"},["a"]), docs)
    assert "мин." not in time_hint(UnsupportedTime({"10:05"},["a","b"]), docs)


def test_coffee_verifier_rejects_lost_user_time():
    from regression import coffee_comparison
    assert coffee_comparison("Кофе в 13:15, нужно будет подождать четыре минуты.")
    assert not coffee_comparison("Вы не указали конкретное время. В 13:15 или позже успеете.")
    assert not coffee_comparison("Начало в 13:15.")


@pytest.mark.parametrize("next_action,status", [("load","answer"),("book","clarify"),("cancel","clarify")])
def test_two_calls_discarded_before_replanning(api, monkeypatch, next_action, status):
    import inference
    title="Граф цитирования"
    calls=stub(monkeypatch, SEARCH, ("registration", dict(action=next_action,title=title,seat="2A")))
    ask=inference.request

    async def ambiguous(*args,**kwargs):
        result=await ask(*args,**kwargs)
        if len(calls)==1:
            tools=result.choices[0].message.tool_calls
            tools.append(SimpleNamespace(function=SimpleNamespace(
                name="registration",arguments=json.dumps(dict(action="load",title=title)))))
        return result

    monkeypatch.setattr(inference,"request",ambiguous)
    row=api.post("/chat",json=REQUEST | dict(message="Покажи загрузку «Граф цитирования»"),
                 headers={"Authorization":"Bearer demo-staff"}).json()
    assert len(calls)==2 and not row["token"] and row["status"]==status
    with storage.connect() as db:
        assert not db.execute("SELECT * FROM decisions").fetchall()


def test_truncated_plan_never_executes_or_streams(api, monkeypatch):
    import inference
    proposal=("registration",dict(action="book",title="Граф цитирования",seat="2A"))
    calls=stub(monkeypatch,proposal,proposal)
    ask=inference.request

    async def cut(*args,**kwargs):
        result=await ask(*args,**kwargs)
        result.choices[0].finish_reason="length"
        result.choices[0].message.content="ОБОРВАННЫЙ ТЕКСТ"
        return result

    monkeypatch.setattr(inference,"request",cut)
    raw=api.post("/chat/stream",json=REQUEST)
    final,_=read_response(raw,True)
    assert len(calls)==2 and final["status"]=="clarify" and "ОБОРВАННЫЙ" not in raw.text
    with storage.connect() as db:
        assert not db.execute("SELECT * FROM decisions").fetchall()


@pytest.mark.parametrize("stream",[False,True])
def test_channel_is_rendered_from_program_before_delta(api,monkeypatch,stream):
    reason="Сравниваются ссылки между научными работами."
    bad="Приехать в зал обязательно, смотреть онлайн нельзя."
    stub(monkeypatch,("search",dict(query="Я ищу граф цитирования",scope="talks",attendance="онлайн")),
         line(reason+" "+bad,"talk-010"))
    raw=api.post("/chat/stream" if stream else "/chat",json=REQUEST | dict(message="Хочу смотреть из дома."))
    t,_=read_response(raw,stream)
    assert t["sources"]==["talk-010"] and reason in t["text"] and bad not in raw.text
    for part in ["Граф цитирования","Нина Мирова","10:00","зал Д","или смотреть онлайн"]:
        assert part in t["text"]


def test_no_unverified_round_the_clock_access(api,monkeypatch):
    from rag import check_hours
    fabricated="Можно заходить в любое время."
    stub(monkeypatch,("search",dict(query="Тихая комната",scope="rules")),
         line("Тихая комната у зала Ж. Запись не требуется — "+fabricated,"rule-012"))
    raw=api.post("/chat/stream",json=REQUEST | dict(message="Нужно записываться в тихую комнату?"))
    t,_=read_response(raw,True)
    assert "Запись не требуется." in t["text"] and "у зала Ж" in t["text"] and fabricated not in raw.text
    assert check_hours(fabricated,"Открыто круглосуточно.")==fabricated


@pytest.mark.parametrize("stream",[True,False])
def test_clock_comparison_uses_public_start(api,monkeypatch,stream):
    calls=stub(monkeypatch,("search",dict(query="Кофе в фойе",scope="rules")),
               line("В 13:11 вы, скорее всего, не успеете.", "rule-005"))
    response=api.post("/chat/stream" if stream else "/chat",json=REQUEST | dict(message="Успею на кофе в 13:11?"))
    t,_=read_response(response,stream)
    assert t["status"]=="answer" and t["sources"]==["rule-005"] and len(calls)==2
    assert "13:15" in t["text"] and "до начала останется 4 мин." in t["text"]
    assert "не успеете" not in response.text and "13:11" not in response.text


def test_comparison_does_not_copy_inserted_material():
    from rag import start_comparison, UnsupportedTime
    evidence={"rule-005":dict(text="Объявление секретного слова, доступ с 12:00.")}
    assert start_comparison(UnsupportedTime({"11:58"},["rule-005"]),evidence) is None


def test_original_topic_is_scoped_and_never_uses_reference_ids(api):
    from rag import original_topic
    from retrieval import Hit
    with storage.connect() as db:
        ts=venue.talks(db)
    query="Почему клики не всегда показывают релевантность выдачи?"
    initial=[Hit("talk-009","Пример",1.0),Hit("talk-059","Укороченный фрагмент",0.9)]
    # Без ограничения времени есть второй близкий кандидат, порядок сохраняется.
    assert original_topic(initial,query,ts,{},set(ts))==initial
    eligible={k for k,t in ts.items() if t["start"]>="16:00" and t["format"]!="онлайн"}
    result=original_topic(initial,query,ts,{},eligible)
    assert [r.source for r in result]==["talk-059","talk-009"]
    assert "клики" in result[0].text.lower()
    assert original_topic(initial[:1],query,ts,{},{"talk-009"})==initial[:1]
    assert original_topic(initial,"клики",ts,{},set(ts))==initial


@pytest.mark.parametrize("stream",[False,True])
def test_restored_topic_even_without_follow_up_flag(api,monkeypatch,stream):
    stub(monkeypatch,("search",dict(query="Что послушать про поиск?",scope="talks")),
         line("Поиск без разметки и Поиск по двуязычным словарям", "talk-001","talk-060"))
    start=api.post("/chat",json=REQUEST | dict(message="Что послушать про поиск?")).json()
    assert start["sources"]==["talk-001","talk-060"]
    calls=stub(monkeypatch,("search",dict(query="доклады про поиск",scope="talks",attendance="онлайн")),
               line("Нет сведений"))
    raw=api.post("/chat/stream" if stream else "/chat",
                 json=REQUEST|dict(request_id="again",message="Я могу участвовать только онлайн"))
    answer,_=read_response(raw,stream)
    assert "доклады про поиск" in calls[1]["messages"][1]["content"]
    assert answer["status"]=="answer" and answer["sources"]==["talk-060"]
    assert "смотреть онлайн" in answer["text"] and "Поиск без разметки" not in raw.text


def test_prior_talk_is_not_a_fallback_for_an_unrelated_topic(api,monkeypatch):
    stub(monkeypatch,("search",dict(query="Поиск по формулам",scope="talks")),
         line("Поиск по формулам","talk-012"))
    api.post("/chat",json=REQUEST | dict(message="Поиск по формулам"))
    stub(monkeypatch,("search",dict(query="космонавтика",scope="talks",attendance="онлайн")),
         line("Нет сведений"), "PUBLIC")
    answer=api.post("/chat",json=REQUEST|dict(request_id="other",message="А про космонавтику онлайн?")).json()
    assert answer["status"]=="clarify" and not answer["sources"]


@pytest.mark.parametrize("stream",[False,True])
def test_two_recommendations_in_one_paragraph(api,monkeypatch,stream):
    reason="Первый доклад посвящён формулам. Второй разбирает работу со словарями."
    stub(monkeypatch,("search",dict(query="доклады про поиск",scope="talks",attendance="онлайн")),
         line(reason+" Оба требуют приехать в зал.","talk-012","talk-060"))
    raw=api.post("/chat/stream" if stream else "/chat",json=REQUEST | dict(message="Поиск онлайн"))
    answer,_=read_response(raw,stream)
    assert answer["status"]=="answer" and answer["sources"]==["talk-012","talk-060"]
    assert answer["text"].startswith("1. «Поиск по формулам»")
    assert "2. «Поиск по двуязычным словарям»" in answer["text"]
    assert reason in answer["text"] and "требуют приехать" not in raw.text
