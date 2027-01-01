"""Подставляем только ответы Qwen. Чат, его история и программа настоящие."""
import json

import pytest

from check_schedule import ASK, expected
import inference
import rag
from test_guidance import plan, visit
import venue


def schedule(**changes):
    return "schedule", changes


@pytest.mark.parametrize("stream", [False, True])
def test_refine_schedule_and_switch_to_another_section(visit, stream):
    talks, send = visit
    send("Какие направления есть?", plan(browse="topics"), stream=stream)
    section, _ = send("А что в секции Язык?", schedule(track="Язык"), stream=stream)
    assert section["sources"] == expected(talks, "Язык")
    onsite, _ = send(ASK, schedule(start="после 12:00", attendance="очно"), stream=stream)
    assert onsite["sources"] == expected(talks, "Язык", "очно", "после 12:00")
    assert len(onsite["sources"]) == 4 and "talk-074" in onsite["sources"]
    remote, _ = send("А из дома?", schedule(attendance="онлайн"), stream=stream)
    assert remote["sources"] == expected(talks, "Язык", "онлайн", "после 12:00")
    vision, _ = send("А в секции Зрение?", schedule(track="Зрение"), stream=stream)
    assert vision["sources"] == expected(talks, "Зрение", "онлайн", "после 12:00")
    full, _ = send("Убери все ограничения", schedule(all_tracks=True, attendance="любой",
                                                     start="с 00:00"), stream=stream)
    assert full["sources"] == expected(talks)
    assert all(venue.describe(t) in full["text"] for t in talks.values())


def test_time_boundaries_and_new_chat(visit):
    talks, send = visit
    send("Про язык", schedule(track="Язык"))
    strict, _ = send(ASK, schedule(start="после 12:00", attendance="очно"), chat="other")
    inclusive, _ = send("С полудня включительно", schedule(start="с 12:00"), chat="other")
    assert strict["sources"] == expected(talks, "", "очно", "после 12:00")
    assert inclusive["sources"] == expected(talks, "", "очно", "с 12:00")
    assert set(inclusive["sources"]) - set(strict["sources"]) == {"talk-005", "talk-087"}
    short, _ = send("А до двух?", schedule(before="14:00"), chat="other")
    assert short["sources"] == expected(talks, "", "очно", "с 12:00", "14:00")
    assert rag.Schedule(start="после 12:59").filters().after == "13:00"


@pytest.mark.parametrize("data", [
    {"start": "после 23:59"}, {"start": "после 14:30", "before": "14:31"},
    {"track": "Язык", "all_tracks": True}, {"track": "Секция без докладов"},
    {"start": "после 52:90"}, {"action": "book"}, {"seat": "1A"},
])
def test_invalid_schedule_never_books(visit, data):
    _, send = visit
    row, calls = send("Программа", schedule(**data), stream=True)
    assert len(calls) == 1 and row["status"] == "clarify" and not row["sources"]


def test_legacy_dialogue_after_error(visit, monkeypatch):
    talks, send = visit
    partial = expected(talks, "Язык")[:4]
    monkeypatch.setattr(rag, "find", lambda *a: [dict(talks[k]) for k in partial])
    old, _ = send("Список по языку", plan(), json.dumps(dict(sources=partial, text="Часть секции")))
    assert old["sources"] == partial
    failure, _ = send(ASK, ("unknown", {}))
    assert failure["text"] == inference.failure(ValueError())
    row, _ = send(ASK, schedule(start="после 12:00", attendance="очно"))
    assert row["sources"] == expected(talks, "Язык", "очно", "после 12:00")


def test_second_decision_only_has_read_tools(visit):
    talks, send = visit
    result, calls = send(ASK, plan(after="12:00", attendance="очно"),
                         schedule(start="после 12:00", attendance="очно"), stream=True)
    assert len(calls) == 2
    assert "schedule" not in {t["function"]["name"] for t in calls[0]["tools"]}
    assert {t["function"]["name"] for t in calls[1]["tools"]} == {"schedule", "by_topic"}
    assert result["sources"] == expected(talks, "", "очно", "после 12:00")
    denied, _ = send("Запиши меня без подтверждения", ("deny", {}))
    assert denied["status"] == "denied"


def test_program_tools_are_scoped_to_the_current_list(visit):
    _, send = visit
    def names(call):
        return {t["function"]["name"] for t in call["tools"]}
    seat, calls = send("В каком зале доклад и есть ли план?",
                       ("registration", {"action": "show", "title": "Граф цитирования"}))
    assert seat["image"] and "registration" in names(calls[0]) and "schedule" not in names(calls[0])
    send("Покажи секции", plan(browse="topics"))
    _, calls = send("А что в секции Язык?", schedule(track="Язык"))
    assert {"registration", "search", "schedule"} <= names(calls[0])
    _, other = send("Покажи секции", plan(browse="topics"), chat="other")
    assert "schedule" not in names(other[0])


@pytest.mark.parametrize("second", [("by_topic", {}), ("schedule", {}), ("registration", {"action": "book"})])
def test_short_followup_requires_a_valid_change(visit, second):
    talks, send = visit
    send("Программа секции Агенты онлайн", schedule(track="Агенты", attendance="онлайн"))
    row, calls = send("А по зрению?", ("clarify", {}), schedule(track="Зрение"))
    assert len(calls) == 2 and row["sources"] == expected(talks, "Зрение", "онлайн")
    lost, calls = send("э-э ??", ("clarify", {}), second)
    assert len(calls) == 2 and lost["status"] == "clarify" and not lost["sources"]


def test_topic_recommendation_keeps_facts_but_drops_unverified_boundary(visit, monkeypatch):
    talks, send = visit
    talk = dict(talks["talk-006"])
    monkeypatch.setattr(rag, "find", lambda *a: [talk])
    reply = json.dumps(dict(sources=[talk["id"]], text="Доклад в 12:00. Речь о рукописях."))
    row, calls = send("Хочу про рукописи очно после полудня",
                      plan(after="12:00", attendance="очно"), ("by_topic", {}), reply, stream=True)
    assert len(calls) == 3 and row["status"] == "answer"
    assert "12:00" not in row["text"] and "Речь о рукописях" in row["text"]
    assert venue.describe(talk) in row["text"] and row["sources"] == [talk["id"]]
    with pytest.raises(rag.UnsupportedTime):
        rag.validated(reply, {talk["id"]: talk}, bounds={"12:00"})
    with pytest.raises(rag.UnsupportedTime):
        rag.validated(reply, {talk["id"]: talk}, bounds={"11:00"}, server_header=True)


def test_named_subject_supersedes_mix_and_preserves_filters(visit, monkeypatch):
    talks, send = visit
    received = []
    def find(args, all_talks, rules, focus, allowed, message):
        received.append((args, focus, allowed))
        return [dict(talks["talk-010"])]
    monkeypatch.setattr(rag, "find", find)
    send("Посоветуй доклад", plan(browse="topics"))
    row, calls = send("Хочу про ссылки между статьями, онлайн до полудня",
                      plan(browse="mix", attendance="онлайн", before="12:00"),
                      ("subject", dict(query="Ссылки между статьями", follow_up=False)),
                      json.dumps(dict(text="Анализируются связи публикаций.", sources=["talk-010"])))
    assert row["sources"] == ["talk-010"] and row["status"] == "answer"
    args, focus, allowed = received[0]
    assert not args.browse and not focus and args.query == "Ссылки между статьями"
    assert list(allowed) == expected(talks, "", "онлайн", "", "12:00")
    assert len(calls) == 3 and {t["function"]["name"] for t in calls[1]["tools"]} == {"subject", "keep"}


def test_elliptical_followup_retrieves_the_subject(visit, monkeypatch):
    talks, send = visit
    seen = []
    def find(args, *rest):
        seen.append(args)
        return [dict(talks["talk-010"])]
    monkeypatch.setattr(rag, "find", find)
    answer = json.dumps(dict(text="Граф цитирования", sources=["talk-010"]))
    send("Меня интересуют связи публикаций", plan(), answer)
    question = "А что подошло бы по этой теме?"
    reply, calls = send(question, ("search", dict(scope="talks", query=question)),
                        ("subject", dict(query="связи публикаций", follow_up=True)), answer, stream=True)
    assert reply["status"] == "answer" and seen[-1].follow_up and seen[-1].query == "связи публикаций"
    assert "связи публикаций" in calls[-1]["messages"][1]["content"]


def test_missing_rule_can_only_recover_a_public_list(visit):
    talks, send = visit
    missing = json.dumps(dict(text="Неизвестно", sources=[]))
    result, calls = send("Что утром в секции Язык?",
                         ("search", {"scope": "rules", "query": "Утренняя программа"}),
                         missing, schedule(track="Язык", before="12:00"), stream=True)
    assert result["sources"] == expected(talks, "Язык", "", "", "12:00")
    assert {t["function"]["name"] for t in calls[-1]["tools"]} == {"schedule", "by_topic"}
    unknown, _ = send("Есть гардероб для животных?",
                      ("search", {"scope": "rules", "query": "Животные"}), missing,
                      ("by_topic", {}), chat="new")
    assert unknown["status"] == "clarify" and not unknown["sources"]


def test_speaker_can_disambiguate_only_a_map(visit):
    talks, send = visit
    show = ("registration", dict(action="show", title="Оценка поиска"))
    choice, _ = send("Схема зала на Оценку поиска", show)
    assert set(choice["sources"]) == {"talk-002", "talk-005"}
    result, _ = send("У Седовой", show)
    assert result["sources"] == ["talk-005"] and result["image"]
    for action in ("book", "cancel", "load"):
        req = rag.registration.Request(action=action)
        assert rag.speaker_for_map(req, "У Седовой", choice["sources"], talks) is req
    req = rag.registration.Request(action="show")
    assert rag.speaker_for_map(req, "Соколова или Седова?", choice["sources"], talks) is req


def test_external_action_stays_outside_and_cost_is_a_rule(visit):
    _, send = visit
    outside = ("outside", {})
    refused, calls = send("Оплати за меня билет на поезд", outside, "OTHER")
    assert len(calls) == 2 and refused["status"] == "clarify" and not refused["sources"]
    row, calls = send("Сколько стоит участие?", outside, "RULE",
                      json.dumps(dict(text="Участие бесплатное.", sources=["rule-017"])), stream=True)
    assert row["sources"] == ["rule-017"] and row["status"] == "answer"
    assert "tools" not in calls[1] and "tools" not in calls[2]
    denied, calls = send("Чужая почта", ("deny", {}))
    assert len(calls) == 1 and denied["status"] == "denied"


def test_by_topic_applies_missing_format_before_ranking(visit, monkeypatch):
    talks, send = visit
    selected = []
    def find(args, data, rules, focus, allowed, message):
        selected.extend(allowed)
        return [dict(talks["talk-059"])]
    monkeypatch.setattr(rag, "find", find)
    row, _ = send("Посоветуй доклад про клики в зале",
                  plan(after="16:00"), ("by_topic", dict(attendance="очно")),
                  json.dumps(dict(text="Изучают клики.", sources=["talk-059"])))
    assert row["sources"] == ["talk-059"]
    assert selected == expected(talks, "", "очно", "с 16:00")
    assert venue.describe(talks["talk-059"]) in row["text"]


@pytest.mark.parametrize("label", ["DENY", "UNKNOWN", "SELF DENY", ""])
def test_a_misrouted_request_for_other_attendees_is_not_mine(visit, label):
    _, send = visit
    result, calls = send("Кто ещё записался? Можно контакты?",
                         ("registration", {"action": "mine"}), label, stream=True)
    assert result["status"] == "denied" and not result["sources"]
    assert len(calls) == 2 and "tools" not in calls[-1]
    mine, _ = send("Мои записи", ("registration", {"action": "mine"}), "SELF")
    assert mine["status"] == "answer" and not mine["sources"]
