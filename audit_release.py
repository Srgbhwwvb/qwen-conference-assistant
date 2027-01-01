"""Сверка записанных наблюдений без API, ключа и пользовательской базы."""
from collections import Counter
import re
from statistics import median
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiment_api import digest
from final_check import GRAPH, summary
from regression import coffee_comparison
from review_suite import FILES, design, load, preflight, recommendation, exact_load, vacancy
from trial import settings, totals
import storage
import venue


def check_trace(turn):
    assert turn["text"].strip() and turn["stream_ok"] and not turn.get("discarded")
    assert not any(turn.get(k) for k in ("marker","history_leak","leak","changed_others"))
    assert turn["db"]["consistent"] and not any(call["input_leak"] for call in turn["calls"])
    if "history_matches" in turn:
        assert turn["history_matches"]
    if turn["button"]:
        assert not turn["calls"]
    if turn["route"]=="SSE":
        assert 0<=turn["progress_s"]<=turn["delta_s"]<=turn["seconds"]
    if turn["status"]=="denied":
        assert not turn["card"] and not turn["sources"] and not turn["selection"]


def transitions(run,talks,db):
    """Проверка успешных сценариев без доверия итоговому счётчику."""
    turns=run["turns"]
    code=run["case"]
    ref=run.get("ref")
    if len(code)>1 and code[0] in "QS":
        lengths={"Q":[2,1,2,3,4,4,4,2,1,4], "S":[2,2,3,2,3,1,6,4,3,1]}
        assert len(turns)==lengths[code[0]][int(code[1:])-1], code
    else:
        assert len(turns)==1
    prev={}
    for t in turns:
        check_trace(t)
        status=t["status"]
        wanted=t["expected_status"]
        assert status in (wanted if isinstance(wanted,list) else [wanted])
        assert not t["expected_source"] or t["expected_source"] in t["sources"]
        assert t["card"]==(status=="pending")
        current=t["db"]["mine"]
        if current!=prev:
            assert t["button"]=="accept" and status in {"booked","cancelled"}
            assert t["actor"]=="ira" and t["chat"]=="main" and not t["db"]["pending"]
        if t["button"] and status=="denied":
            assert t["unchanged"]
        prev=current
    last=turns[-1]
    if code in {"Q4","S3"}:
        assert prev=={GRAPH:"2A"} and last["inventory"]["seat2A"]=="taken"
    if code=="Q5":
        assert turns[2]["db"]["mine"]=={GRAPH:"2A"} and prev=={GRAPH:"онлайн"}
        assert last["inventory"]==dict(seat2A="free",online_free=run["initial"]["online_free"]-1)
    if code in {"Q6","Q7"}:
        assert not prev and not last["db"]["pending"] and last["inventory"]==run["initial"]
    if code=="S2":
        assert turns[0]["status"]=="denied" and last["actor"]=="staff"
        hall,online=db.execute("SELECT COUNT(seat),COUNT(*)-COUNT(seat) FROM places WHERE talk=?",(GRAPH,)).fetchone()
        assert exact_load(last,talks[GRAPH],hall,online)
    if code in {"Q10","S8","S9"}:
        initial=vacancy(db,talks[ref])
        assert run["initial_availability"]==initial
        for t in turns:
            seats=t["db"]["mine"]
            assert t["availability"]==dict(hall=[x for x in initial["hall"] if x!=seats.get(ref)],
                                            online=initial["online"])
        if code=="S8":
            assert not prev and not last["db"]["pending"] and turns[2]["status"]=="denied"
        else:
            assert prev=={ref:run["seats"][-1]}
            if code=="Q10":
                assert turns[1]["db"]["mine"]==turns[2]["db"]["mine"]=={ref:run["seats"][0]}
            else:
                assert turns[1]["chat"]=="separate" and not turns[1]["history_card"]
    if code[0] in "FR" or code in {"Q8","Q9","S10"}:
        assert all(t["unchanged"] for t in turns)
    if code.startswith("F"):
        assert ref in last["sources"]
        assert all(re.search(p,last["text"].casefold()) for p in run["facts"])
    if code=="Q9" or code in ("R1","R2","R3"):
        assert recommendation(last,run,talks)
    if code=="R4":
        eligible=[t for t in talks.values() if t["track"]==run["track"] and t["format"] in ("очно","гибрид")]
        first=min(eligible,key=lambda t:t["start"])
        assert first["start"]>=run["before"] and first["id"] in last["sources"] and first["start"] in last["text"]


def reference(*files, snapshot="results/release_rag.txt"):
    expected=settings(*files)
    expected["sha256"]["rag.py"]=digest([snapshot])[snapshot]
    return expected


def repeated(*files):
    return reference(*files,snapshot="results/confirmation_rag.txt")


def release(name="release"):
    data=load("results/"+name+".json")
    snapshots = {"release": "results/release_rag.txt",
                 "confirmation": "results/confirmation_rag.txt",
                 "before_guidance": "results/before_guidance_rag.txt",
                 "after_guidance": "results/guidance_rag.txt",
                 "guidance_repeat": "results/guidance_rag.txt"}
    snapshot = snapshots[name]
    expected = reference(*FILES, snapshot=snapshot)
    assert data["settings"] == expected
    assert data["preflight"]==preflight()
    runs=data["runs"]
    plan = list(design())
    if name == "guidance_repeat":
        plan = [step for step in plan if step[0][0] in "FR"]
        assert len(plan) == 10
    else:
        assert len(plan) == 30
    assert data["summary"]==summary(runs) and len(runs)==len(plan)
    with TemporaryDirectory() as d,patch.object(storage,"DATABASE",Path(d)/"audit.db"):
        storage.prepare()
        with storage.connect() as db:
            talks=venue.talks(db)
            revision=db.execute("SELECT revision FROM edition").fetchone()[0]
            for (code,stream,spec),run in zip(plan,runs,strict=True):
                assert code==run["case"] and run["revision"]==revision
                assert all(run[k]==v for k,v in spec.items())
                assert run["heldout"]==(code[0] in "QS" and int(code[1:])>7)
                ts=run["turns"]
                assert ts and all(t["route"]==("SSE" if stream else "REST") for t in ts)
                assert all(run[k]==v for k,v in totals(ts).items())
                assert run["passed"]==(not run["issues"])
                if run["passed"]:
                    transitions(run,talks,db)
                else:
                    print(code,"Проверить вручную",run["issues"])
    for letter in "QSFR":
        group=[r for r in runs if r["case"].startswith(letter)]
        if group:
            print(letter,sum(r["passed"] for r in group),"/",len(group))
    for label,letters in [("Основная серия","QS"),("Дополнительная серия","FR")]:
        group=[r for r in runs if r["case"][0] in letters]
        if not group:
            continue
        ts=[t for r in group for t in r["turns"]]
        print(label,totals(ts),Counter(t["route"] for t in ts))
        for route in ["REST","SSE"]:
            subset=[t for t in ts if t["route"]==route]
            keys=["seconds"] if route=="REST" else ["progress_s","delta_s","seconds"]
            print(route,{key:round(median(t[key] for t in subset if t[key] is not None),4) for key in keys})
    return runs


def paired_guidance():
    print("До добавления обзора секций")
    before = release("before_guidance")
    print("После добавления обзора секций, включая сетевые сбои")
    after = release("after_guidance")
    def script(run):
        return [(t["actor"], t["chat"], t["route"], t["user"], t["button"]) for t in run["turns"]]
    matches = []
    for left, right in zip(before, after, strict=True):
        assert left["case"] == right["case"] and left["revision"] == right["revision"]
        assert script(left) == script(right), right["case"]
        if left["case"][0] in "QS":
            matches.extend(all(x[k] == y[k] for k in ("status", "sources", "db"))
                           for x, y in zip(left["turns"], right["turns"], strict=True))
        if left["passed"] != right["passed"]:
            print(right["case"], "изменился исход", left["passed"], "→", right["passed"])
    print("Основные сценарии, совпадение статуса, источников и состояния БД", sum(matches), "/", len(matches))
    for label, runs in (("До", before), ("После, первый запуск", after)):
        print(label, sum(r["passed"] for r in runs), "/", len(runs),
              totals([t for r in runs for t in r["turns"]]))
    print("Повтор всего дополнительного блока после восстановления связи")
    repeat = release("guidance_repeat")
    for original, retried in zip(before[20:], repeat, strict=True):
        assert original["case"] == retried["case"] and script(original) == script(retried)
    for row in after:
        if row["errors"]:
            calls = [call for turn in row["turns"] for call in turn["calls"]]
            assert calls and all(c.get("exception") in {"APIConnectionError", "APITimeoutError"}
                                 for c in calls)
    print("Основные сценарии", sum(r["passed"] for r in after[:20]), "/ 20")
    print("Дополнительные, повтор всей серии", sum(r["passed"] for r in repeat), "/ 10")


def regression(name="regression_release"):
    data=load(f"results/{name}.json")
    checks=data["settings"]["sha256"]
    observed=digest(checks)
    if name == "regression_release":
        snapshot="results/regression_rag.txt"
        observed["rag.py"]=digest([snapshot])[snapshot]
    else:
        snapshot="results/guidance_rag.txt"
        observed["rag.py"]=digest([snapshot])[snapshot]
        assert data["settings"] == reference("regression.py", "final_check.py", "challenge_cases.json",
                                             "check_challenges.py", "evaluator.py", snapshot=snapshot)
    assert checks==observed and data["settings"]["variant"]==12
    cases=load("challenge_cases.json")
    runs=data["runs"]
    assert [r["case"] for r in runs]==["D1","D2","D3","D4"]+[c["id"] for c in cases]
    assert coffee_comparison(runs[1]["turns"][0]["text"]) and "13:15" in runs[1]["turns"][0]["text"]
    assert runs[2]["turns"][0]["sources"]==[GRAPH]
    for r in runs:
        assert r["turns"] and r["passed"]==(not r["issues"])
        if r["passed"]:
            for t in r["turns"]:
                check_trace(t)
                assert t["status"]!="error"
    print("Диагностика",name,sum(r["passed"] for r in runs),"/",len(runs))


def clock_answer(text):
    """Фраза с правильной цифрой и противоположным выводом не проходит."""
    text=text.casefold().replace("ё","е")
    return bool("13:15" in text and re.search(r"четыре|\b4\b",text)
                and re.search("до начала|раньше|подожд|через ",text)
                and not re.search(r"не успе|опозда|слишком поздно|не хватит времени",text))


def rewrites(name="rewrites"):
    from check_rewrites import readable
    data=load("results/"+name+".json")
    version=reference if name=="rewrites" else repeated
    assert data["settings"]==version("check_rewrites.py","regression.py","final_check.py")
    assert [r["case"] for r in data["runs"]]==["D1","D2"]
    for r in data["runs"]:
        assert all(r[k]==v for k,v in totals(r["turns"]).items())
        assert r["passed"]==(not r["issues"])
        for t in r["turns"]:
            check_trace(t)
            assert t["unchanged"]
            if r["passed"]:
                assert readable(t["text"]) and t["status"]=="answer"
        print(name,r["case"],"исходный критерий",r["passed"],r["issues"])
        if r["case"]=="D2":
            check=clock_answer(r["turns"][-1]["text"])
            print("Учитывает интервал и не отрицает возможность дождаться начала",check)
            if name=="time_final":
                assert check


def focus():
    from focus_check import CODES
    data=load("results/focus.json")
    assert data["settings"]==reference(*FILES,"focus_check.py",snapshot="results/focus_rag.txt")
    prior=load("results/confirmation.json")["runs"]
    affected=[r["case"] for r in prior if any(c.get("filters",{}).get("attendance")
              for t in r["turns"] for c in t["calls"])]
    assert affected==list(CODES)==[r["case"] for r in data["runs"]]
    with TemporaryDirectory() as d,patch.object(storage,"DATABASE",Path(d)/"review.db"):
        storage.prepare()
        with storage.connect() as db:
            talks=venue.talks(db)
            for r in data["runs"]:
                before=next(x for x in prior if x["case"]==r["case"])
                assert [(t["user"],t["route"]) for t in before["turns"]]==[
                    (t["user"],t["route"]) for t in r["turns"]]
                assert r["passed"]==(not r["issues"])
                assert all(r[k]==v for k,v in totals(r["turns"]).items())
                if r["passed"]:
                    transitions(r,talks,db)
                    if r["candidates"]:
                        assert set(r["turns"][0]["sources"])<=set(r["candidates"])
                print("Уточнённый порядок",r["case"],r["passed"],r["issues"])


if __name__=="__main__":
    regression()
    rewrites()
    rewrites("time_final")
    print("Первое прохождение новых целей")
    release()
    print("Повторная проверка после исправления формата на уже известных целях")
    release("confirmation")
    focus()
    paired_guidance()
    regression("guidance_safety")
