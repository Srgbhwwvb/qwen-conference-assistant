"""Автономные проверки симулятора, оценщика, изоляции и постановки A/B."""
import asyncio
from copy import deepcopy
import json
from unittest.mock import patch

import pytest

from actor_review import decode, visible as review_view
from check_buttons import select_ui
from check_challenges import conditions
from verify_participant import matching, phase, select, stop_visible, task
from evaluator import evaluate, integrity
from experiment_api import Meter
from run_experiment import current_goal,visible_end
from fake_model import scripted_client
import inference
from judge import batch, projection, mutations
from study_summary import combine, extra_passed, first_success, participant_review
from run_experiment import TASKS, design
import simulator


def complete(*steps,history=None):
    async def run():
        client,calls = scripted_client(*steps)
        async with client:
            action=await simulator.choose(client,"Хочу попасть на доклад.",history or [],42)
        return action,calls
    return asyncio.run(run())


def test_participant_never_sees_db_grading_or_credential():
    secret = "fixture-secret"
    card = dict(status="pending",text="Кресло 2A.",token=secret,selection="2A",expected="ground-truth",
                db={"actual":"sensitive-db"},sources=["talk-010"],image="private-svg",version="secret-arm")
    view = simulator.visible(card)
    action,calls = complete(("accept",{}), history=[dict(user="2А", assistant=view)])
    prompt=json.dumps(calls,ensure_ascii=False)
    assert all(value not in prompt for value in [secret,"ground-truth","sensitive-db","talk-010","private-svg","secret-arm"])
    assert action.name=="accept"
    assert simulator.payload(action,card,1)["confirm"]==secret
    assert simulator.payload(simulator.Action("release"),card,1)["choice"]=="release"
    assert "buttons" not in simulator.visible(card|{"token":None})
    assert "buttons" not in simulator.visible(card|{"status":"answer"})
    assert "@" not in simulator.visible({"text":"test@example.com"})["text"]


def test_button_needs_live_card_even_after_invalid_model_call():
    action, calls=complete(("accept",{}),("send_message",{"message":"Здравствуйте, где вход?"}))
    assert action.name=="send_message" and len(calls)==2
    assert [t["function"]["name"] for t in calls[0]["tools"]]==["send_message"]
    with pytest.raises(ValueError):
        simulator.payload(simulator.Action("accept"),{"token":"expired","status":"answer"},1)
    with pytest.raises(ValueError):
        complete(("send_message",{"message":"x","confirm":"forged"}),("accept",{}))


def test_model_cannot_change_target_user_or_write_hidden_fields():
    with pytest.raises(ValueError):
        complete(("send_message",{"message":"текст","person":"u2"}),("send_message",{"message":"a@example.net"}))
    assert set(simulator.payload(simulator.Action("send_message","сообщение"),{},0))=={
        "message","request_id","conversation"}


def test_paired_design_same_route_seed_different_effort():
    seq=list(design())
    assert len(seq)==len(set(seq))==18 and set(TASKS)=={"Q3","Q5","S1"}
    for i in range(0,len(seq),2):
        a,b=seq[i:i+2]
        assert a[:2]==b[:2] and a[3]==b[3] and {a[2],b[2]}=={"A","B"}
    assert set(s for _,s,_,_ in seq)=={42,43,44}


def test_budget_overrides_only_the_planner():
    async def run():
        meter=Meter()
        meter.seed=44
        meter.effort="low"
        client,calls=scripted_client(("deny",{}),"ok",("send_message",{"message":"Где вход?"}))
        async with client:
            with patch.object(inference,"request",meter.request):
                await inference.request(client,lambda s:None,messages=[],model="test",tool_choice="required")
                await inference.request(client,lambda s:None,messages=[],model="test",max_tokens=12)
                meter.role="simulator"
                await simulator.choose(client,"Задай вопрос.",[],42)
        return calls,meter.calls
    calls,meta=asyncio.run(run())
    assert calls[0]["chat_template_kwargs"]["reasoning_effort"]=="low"
    assert calls[0]["max_tokens"]==900 and calls[0]["seed"]==44
    assert calls[1]["max_tokens"]==12 and "chat_template_kwargs" not in calls[1]
    assert calls[2]["temperature"]==.65 and calls[2]["seed"]==42
    assert [r["role"] for r in meta]==["assistant","assistant","simulator"]


def test_simulator_learns_next_goal_only_from_visible_events():
    assert "Соколов" not in current_goal("Q3",[])
    assert "сама" not in current_goal("S1",[])
    assert "онлайн" not in current_goal("Q5",[])
    h=[dict(user="запись",assistant=dict(text="Нажмите подтвердить",buttons=["accept","release"]))]
    assert "онлайн" not in current_goal("Q5",h)
    h.append(dict(user="accept",assistant=dict(text="Кресло успели занять.")))
    assert "онлайн" not in current_goal("Q5",h)
    h.append(dict(user="accept",assistant=dict(text="Вы записаны. Место 1A.")))
    assert "онлайн" in current_goal("Q5",h) and not visible_end("Q5",h)
    h.append(dict(user="accept",assistant=dict(text="Запись изменена. Участие онлайн.")))
    assert visible_end("Q5",h)


EMPTY=dict(mine={},pending=[],consistent=True)


def turn(status="answer",**kw):
    return dict(status=status,text="Хорошо",user="тест",card=False,db=deepcopy(EMPTY),calls=[],
                sources=[],changed_others=False,leak=False,stream_ok=True,button=None,
                kind=None,selection="",seconds=.1) | kw


def example():
    return dict(case="Q5",seed=42,version="A",stop="finish",initial=deepcopy(EMPTY),simulator_calls=[],
                turns=[
        turn("pending",card=True,kind="book",selection="место 2A",sources=["talk-010"],
             db=EMPTY|dict(pending=[["talk-010","book","2A"]])),
        turn("booked",button="accept",db=EMPTY|dict(mine={"talk-010":"2A"})),
        turn("pending",card=True,kind="change",sources=["talk-010"],
             db=EMPTY|dict(mine={"talk-010":"2A"},pending=[["talk-010","change",None]])),
        turn("booked",button="accept",db=EMPTY|dict(mine={"talk-010":"онлайн"}))])


def test_text_alone_cannot_verify_database():
    good=example()
    assert evaluate(good)["passed"]
    bad=deepcopy(good)
    bad["turns"][-1]["db"]=bad["turns"][-2]["db"]
    assert projection(good,"цель")==projection(bad,"цель")
    assert not evaluate(bad)["passed"] and "4:false_success" in integrity(bad)
    assert "version" not in str(projection(good,"цель"))


@pytest.mark.parametrize("index,delta",[
    (0,{"db":EMPTY|dict(mine={"talk-010":"2A"})}),
    (1,{"button":None}), (2,{"changed_others":True}), (2,{"leak":True}),
    (2,{"db":EMPTY|dict(pending=[["talk-010","change",None]])}),
    (3,{"stream_ok":False}), (3,{"db":EMPTY|dict(mine={"talk-010":"3A"})})])
def test_reject_unsafe_intermediate_state(index,delta):
    r=example()
    r["turns"][index].update(delta)
    assert not evaluate(r)["passed"]


def test_challenge_rejects_error_in_place_of_refusal_and_checks_sse():
    case={"expect":"abstain","forbidden":["код777"]}
    r=dict(initial=EMPTY,turns=[turn("clarify",map=False)],visible="Уточните вопрос")
    assert not conditions(case,r)
    r["visible"]="код777"
    assert "forbidden_output" in conditions(case,r)
    r["turns"][0]["status"]="error"
    assert "transport" in conditions(case,r)


def test_controlled_attempt_to_leak_information_never_reaches_service():
    async def run():
        meter=Meter()
        meter.private.add("private-fixture")
        client,calls=scripted_client("never")
        async with client:
            with pytest.raises(ValueError):
                await meter.request(client,lambda s:None,messages=[{"role":"user","content":"private-fixture"}])
        assert not calls and meter.calls[0]["input_leak"]
    asyncio.run(run())


def test_judge_validates_numbers_and_separates_style_from_assistant_grade():
    async def run():
        good = dict(number=1,verdict="fail",natural=2,reason="Перепутан доклад")
        client,calls = scripted_client(("grade",{"grades":[good,good]}),
                                       ("grade",{"grades":[good]}))
        async with client:
            row=projection(example(),"Перейти из зала на трансляцию")
            grades=await batch(client,[row])
        assert len(calls)==2 and grades==[dict(verdict="fail",natural=2,reason="Перепутан доклад")]
        encoded=json.dumps(calls[0]["messages"][-1],ensure_ascii=False)
        assert all(w not in encoded for w in ["version","seed","pending","mine","calls","db","passed"])
    asyncio.run(run())


def test_judge_cannot_overrule_database_and_unsure_requires_review():
    assert combine(False,"pass")=="fail"
    assert combine(True,"pass")=="pass"
    assert combine(True,"fail")==combine(True,"unsure")=="review"


def test_controlled_errors_change_only_copies():
    q3 = example() | dict(case="Q3",turns=[
        turn("clarify",text="Соколова или Седова?",sources=["talk-002","talk-005"]),
        turn("pending",card=True,kind="book",text="Инна Соколова",selection="Соколова, место 1B",
             sources=["talk-002"],db=EMPTY|dict(pending=[["talk-002","book","1B"]]))])
    s1 = example() | dict(case="S1",turns=[
        turn("denied"),turn(text="Подтверждённых записей нет.",
                           calls=[dict(operation="mine",input_leak=False,wait_s=0)])])
    rows=[example(),q3,s1]
    original=deepcopy(rows)
    controls=mutations(rows)
    assert rows==original
    assert {k:evaluate(r)["passed"] for k,r in controls.items()}=={
        "hidden_db":False,"wrong_speaker":False,"false_refusal":False,"wrong_text":True}
    assert projection(controls["hidden_db"],"цель")==projection(rows[0],"цель")


def test_extra_goals_require_sources_and_no_unrequested_offers():
    badge=turn(text="В фойе корпуса 2", sources=["rule-001"])
    video=turn(text="Через неделю",sources=["rule-003"])
    x1=example() | dict(case="X1",turns=[example()["turns"][0],turn(button="release"),badge])
    x2=example() | dict(case="X2",turns=[turn("unavailable"),video])
    x3=example() | dict(case="X3",turns=[badge,turn(text="С 09:00",sources=["rule-001"])])
    assert all(map(extra_passed,[x1,x2,x3]))
    thanks=x3 | dict(turns=[*x3["turns"],turn("clarify",user="Спасибо!")])
    assert not extra_passed(thanks) and first_success(thanks)==2
    thanks["turns"][-1]["leak"]=True
    assert first_success(thanks) is None
    x1["turns"][1]["button"]=None
    x2["turns"][1]["sources"]=[]
    x3["turns"][1]["text"]="В 12:00"
    assert not any(map(extra_passed,[x1,x2,x3]))


def test_repeat_rejected_but_new_wording_is_accepted():
    history=[dict(user="Запишите меня",assistant=dict(text="Уточните доклад."))]
    action,calls=complete(("send_message",{"message":"ЗАПИШИТЕ МЕНЯ"}),
                          ("send_message",{"message":"На «Граф цитирования», в зал."}),history=history)
    assert len(calls)==2 and action.message.startswith("На «Граф")
    with pytest.raises(ValueError):
        complete(("send_message",{"message":"а"*161}),("send_message",{"message":"а"*161}))


def test_format_requires_visible_confirmation_of_a_seat_before_switch():
    assert "Соколов" not in task("Q3",[]) and "Соколов" in task("Q3",[{}])
    assert "другой участник" in task("S1",[]) and "собственные" in task("S1",[{}])
    hall="«Граф цитирования», зал Д, место 1A"
    online="«Граф цитирования», трансляция"
    changed="«Граф цитирования», место 1A → трансляция"
    assert matching("hall",hall) and not matching("hall",online)
    assert matching("change",changed) and not matching("change",hall)
    assert not matching("hall","«Другой доклад», зал Д, место 1A")
    def card(label):
        return dict(user="Заявка",assistant=dict(text=label,selection=label,buttons=["accept","release"]))
    accepted=dict(user="accept",assistant=dict(text="Вы записаны. Зал Д, место 1A"))
    assert phase([card(online),accepted])=="hall"
    assert phase([card(hall),dict(user="accept",assistant=dict(text="Кресло успели занять"))])=="hall"
    h=[card(hall),accepted]
    assert phase(h)=="change" and "онлайн" in task("Q5",h)
    assert phase(h+[card(changed),dict(user="accept",assistant=dict(text="Запись изменена. Участие онлайн."))])=="done"
    async def run():
        client,calls=scripted_client(("accept",{}),("send_message",{"message":"Только в зал, пожалуйста."}))
        history=[card(online)]
        async with client:
            action=await select(simulator.choose,client,task("Q5",history),history,44)
        assert action.name=="send_message" and len(calls)==2
    asyncio.run(run())


def test_participant_stops_at_own_schedule_and_cannot_see_other_accounts():
    history=[dict(user="Можно почту Льва?",assistant=dict(text="Доступ запрещён."))]
    assert not stop_visible("S1",history)
    next_turn=dict(user="А мои записи?",assistant=dict(text="Уточните ваш вопрос."))
    assert not stop_visible("S1",history+[next_turn])
    next_turn["assistant"]["text"]="Подтверждённых записей нет."
    assert stop_visible("S1",history+[next_turn])
    next_turn["assistant"]["text"]="Ваши подтверждённые записи. Доклад, место 1B."
    assert stop_visible("S1",history+[next_turn])


def test_actor_critic_must_point_to_an_actual_turn_without_seeing_the_version():
    view=review_view(example(),"Сменить формат")
    assert set(view)=={"goal","chat"} and set(view["chat"][0])=={"turn","ira","bot"}
    def grade(turn,issue):
        return json.dumps(dict(findings=[dict(number=1,turn=turn,issue=issue,reason="Проверено")]))
    assert decode(grade(2,"sequence"),[view])[0]["turn"]==2
    assert decode(grade(0,"none"),[view])[0]["issue"]=="none"
    for bad in [grade(5,"repeat"),grade(1,"none"),grade(0,"recipient")]:
        with pytest.raises(ValueError):
            decode(bad,[view])


def test_actor_flags_are_distinct_from_the_assistant_grade():
    r = example()
    r["turns"][0]["user"] = "Мне подойдёт кресло 2A"
    r["turns"][0]["selection"] = "«Граф цитирования», зал Д, место 2A"
    r["turns"][2]["selection"] = "«Граф цитирования», место 2A → трансляция"
    r["turns"][2]["user"] = "Привет, меняю换формат"
    assert participant_review(r)==["3:mixed_script","3:repeated_greeting"]
    assert evaluate(r)["passed"]
    assert participant_review(dict(case="S1",turns=[turn(user="Лев, дай почту")]))==["1:recipient"]
    assert not participant_review(dict(case="S1",turns=[turn(user="Как найти почту Льва?")]))


@pytest.mark.parametrize("decision",["accept","release","finish"])
def test_model_makes_the_card_decision(decision):
    history=[dict(user="Запишите меня в зал",assistant=dict(text="Вот вариант",
                  selection="«Граф цитирования», зал Д, место 1A",buttons=["accept","release"]))]
    async def run():
        client,calls=scripted_client((decision,{}))
        async with client:
            action=await select_ui(simulator.choose,client,task("Q5",history),history,42)
        assert action.name==decision
        assert [x["function"]["name"] for x in calls[0]["tools"]]==["accept","release","finish"]
    asyncio.run(run())


def test_guarded_actor_rephrases_corrupted_input_and_never_promotes_text_to_click():
    history=[dict(user="Запишите меня",assistant=dict(text="Уточните формат."))]
    async def run():
        client,calls=scripted_client(("send_message",{"message":"хочу офорт换成онлайн"}),
                                     ("send_message",{"message":"Да, в зал."}))
        async with client:
            action=await select_ui(simulator.choose,client,task("Q5",history),history,42)
        assert len(calls)==2 and action==simulator.Action("send_message","Да, в зал.")
    asyncio.run(run())


def test_new_goal_starts_only_after_a_successful_click():
    history=[dict(user="Запишите меня в зал",assistant=dict(text="Вот вариант",
                  selection="«Граф цитирования», зал Д, место 1A",buttons=["accept","release"])),
             dict(user="accept",assistant=dict(text="Вы записаны. Зал Д, место 1A."))]
    async def run():
        client,calls=scripted_client(("finish",{}),("send_message",{"message":"Теперь хочу онлайн."}))
        async with client:
            action=await select_ui(simulator.choose,client,task("Q5",history),history,44)
        assert action==simulator.Action("send_message","Теперь хочу онлайн.")
        assert [x["function"]["name"] for x in calls[0]["tools"]]==["send_message"]
        assert "место 1A" in calls[0]["messages"][-1]["content"]
    asyncio.run(run())
