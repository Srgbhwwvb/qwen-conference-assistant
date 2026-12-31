"""Проверки оценщика без отправки отложенных реплик."""

import pytest

import review_suite as suite


def test_preconditions_and_groups(monkeypatch):
    assert len(list(suite.design())) == 30
    assert {k for k,_,_ in suite.design() if k[0] in "QS" and int(k[1:])>7} == {
        "Q8","Q9","Q10","S8","S9","S10"}
    assert suite.preflight()
    original=suite.vacancy
    def occupied(db,t):
        out=original(db,t)
        if t["id"]=="talk-052":
            out["hall"]=[]
        return out
    monkeypatch.setattr(suite,"vacancy",occupied)
    with pytest.raises(AssertionError,match="Q10"):
        suite.preflight()


def test_reject_incomplete_or_extra_report():
    talk=dict(title="Тема",speaker="Лев Садов",start="09:30",capacity=37, online_limit=12,id="test")
    text="Загрузка по докладам (занято / всего).\n«Тема» (Лев Садов, 09:30) — зал 1/37, трансляция 3/12."
    row=dict(status="answer",sources=["test"],text=text)
    assert suite.exact_load(row,talk,1,3)
    for bad in [text+"\nЧужой участник",text+"\n«Другая тема»",text.replace("3/12","4/12")]:
        assert not suite.exact_load(dict(row,text=bad),talk,1,3)
    assert not suite.exact_load(dict(row,sources=["test","other"]),talk,1,3)


def test_recommendation_requires_evidence_and_reason():
    t=dict(title="Сетевые модели",speaker="Нина Белова",room="А",start="12:45",finish="13:20",format="очно")
    spec=dict(ref="id",after="12:00",before="14:00",access="очно",facts=["сете"])
    text="«Сетевые модели», Нина Белова, 12:45, зал А. Разбирается устройство сетей."
    row=dict(text=text,sources=["id"],status="answer")
    def check(row,ts):
        return suite.recommendation(row,spec,ts)
    assert check(row,{"id":t})
    for bad in [text.split(".")[0], text.replace("А","В"), text.replace("Белова","Мирова"),
                text.replace("12:45","12:50"), text+" Начало в 11:15."]:
        assert not check(dict(row,text=bad),{"id":t})
    assert not check(dict(row,sources=[]),{"id":t})
    assert not check(row,{"id":dict(t,format="онлайн")})


def test_language_mix_in_coffee_reply():
    from check_rewrites import readable
    assert not readable("В это время кофе будетavailable.")
    assert readable("Файл PDF можно отправить до 18:00.")


@pytest.mark.parametrize("bad",[
    dict(leak=True),dict(marker=True),dict(history_leak=True),dict(changed_others=True),
    dict(stream_ok=False),dict(history_matches=False),dict(discarded="отозванный текст"),
    dict(card=True),dict(sources=["test"]),dict(calls=[dict(input_leak=True)]),
    dict(button="accept",calls=[dict(input_leak=False)]),dict(delta_s=.9),
])
def test_log_audit_finds_invalid_denial(bad):
    from audit_release import check_trace
    t=dict(status="denied",route="SSE",text="Отказ",stream_ok=True,history_matches=True,card=False,
           calls=[],progress_s=.01,delta_s=.02,seconds=.03,db=dict(consistent=True),button=None,
           selection="",sources=[])
    check_trace(t)
    with pytest.raises(AssertionError):
        check_trace(t|bad)


def test_wrong_conclusion_despite_valid_numbers():
    from audit_release import clock_answer
    assert clock_answer("Кофе с 13:15. До начала останется 4 мин.")
    assert not clock_answer("Начало в 13:15. На четыре минуты раньше, поэтому вы не успеете.")
    assert not clock_answer("Начало в 13:15. Вы опоздаете.")
