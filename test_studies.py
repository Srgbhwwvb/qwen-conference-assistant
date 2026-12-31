from memory_study import Preference, correct


def test_preference_only_public_filters_and_replacement():
    p = Preference()
    row = dict(status="answer", sources=["talk-010"], calls=[dict(filters={
        "attendance": "очно", "before": "11:00", "query": "скрыто"})])
    p.remember(row)
    q = Preference()
    assert not q.filters and "скрыто" not in str(p.prompt("Вопрос", []))
    p.remember(row | dict(sources=["rule-001"], calls=[dict(filters={"attendance": "онлайн"})]))
    assert p.filters == dict(attendance="очно", after="00:00", before="11:00")
    p.remember(row | dict(calls=[dict(filters={"attendance": "онлайн", "after": "15:00"})]))
    assert p.filters == dict(attendance="онлайн", after="15:00", before="23:59")


def test_memory_score_checks_all_sources_and_text():
    a = dict(track="Поиск", format="гибрид", title="Тест", start="16:00")
    talks = {"a": a, "b": a | {"format": "очно"}}
    row = dict(status="answer", text="Тест в 16:00", sources=["a"])
    def ok(**changes):
        return correct(row | changes, talks, "онлайн", "15:00", "23:59")
    assert ok() and not ok(text="Что-то") and not ok(sources=[])
    assert not ok(sources=["a","b"]) and not ok(status="denied")


def test_selection_is_safe_and_deterministic():
    from planning_study import select
    import pytest
    book = dict(tool="registration", args={"action": "book", "seat": "2A"})
    deny = dict(tool="deny", args={})
    assert select([book, deny, book]) == 1
    assert select([None, book, book]) == 1
    assert select([dict(tool="search", args={}), book, book]) == 1
    with pytest.raises(ValueError):
        select([None, None])


def test_candidate_rejects_unknown_role_and_multiple_actions():
    from types import SimpleNamespace as Obj
    from planning_study import candidate
    def reply(*args):
        tools = [Obj(function=Obj(name="registration", arguments=a)) for a in args]
        return Obj(choices=[Obj(message=Obj(tool_calls=tools))])
    good = '{"action":"mine"}'
    assert candidate(reply(good))["args"] == {"action":"mine"}
    assert candidate(reply(good, good)) is None
    assert candidate(reply('{"action":"mine","person":"u2"}')) is None
