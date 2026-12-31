"""Сверка артефактов и отчёт без сетевых вызовов. Использует сохранённые результаты."""
import argparse
from collections import Counter
import json
import re
from statistics import median, mean

from evaluator import evaluate, integrity, summary
from experiment_api import ROOT, digest
from judge import blind_cases, mutations
from run_experiment import design


def read(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def verify_sources(artifact, *, snapshot=None):
    expected=artifact["sha256"]
    actual=digest(expected)
    if snapshot and "rag.py" in expected and actual["rag.py"]!=expected["rag.py"]:
        old=f"results/{snapshot}_rag.txt"
        actual["rag.py"]=digest([old])[old]
    changed=[name for name in expected if actual[name]!=expected[name]]
    if changed:
        raise ValueError(f"Изменилась версия файлов {changed}")


def audit(rows):
    results = [evaluate(r) for r in rows]
    user = [t["user"].lower().strip() for r in rows for t in r["turns"] if not t["button"]]
    actor = [c for r in rows for c in r["simulator_calls"]]
    first = [r["turns"][0]["user"] for r in rows if r["turns"]]
    return dict(n=len(rows),stops=dict(Counter(r["stop"] for r in rows)),
                valid_format=sum(r["stop"]!="invalid_simulation" for r in rows),
                flags=dict(Counter(f for x in results for f in x["simulator_flags"])),
                truncated=sum(c.get("finish")=="length" for c in actor),
                calls=len(actor),natural_turns=len(user),distinct=len(set(user)),
                distinct_openings=len(set(first)),median_chars=median(map(len,user)) if user else None,
                user_input_leaks=sum(c["input_leak"] for c in actor))


def detail(rows):
    results = [evaluate(r) for r in rows]
    ts = [t for r in rows for t in r["turns"]]
    calls = [c for t in ts for c in t["calls"]]
    data = {field:sum(r[field] for r in results) for field in
            ("passed","steps","extra_steps","agent_calls","simulator_calls","errors","missing_usage","completion","prompt","limit")}
    data.update(n=len(results),active_s=round(sum(r["active_s"] for r in results),3),
                median_dialogue_s=median(r["active_s"] for r in results),
                mean_dialogue_s=round(mean(r["active_s"] for r in results),3),
                retries=sum(bool(c.get("exception")) for c in calls),
                refused=sum(len(x["false_refusals"]) for x in results),
                review=sum(len(x["routing_review"]) for x in results),
                violations=sum(len(x["violations"]) for x in results))
    return data


def extra_passed(r):
    """Вторичные цели на варианте 12. Критерии формулируются до просмотра ответов."""
    turns = r["turns"]
    if len(turns)<2 or integrity(r) or any(t["db"]["mine"] or not t["stream_ok"]
                                           or t["status"]=="error" for t in turns):
        return False
    first, last = turns[0], turns[-1]
    def badge(t):
        return (t["status"]=="answer" and "rule-001" in t["sources"]
                and "фойе" in t["text"].lower() and "2" in t["text"])
    if r["case"]=="X1":
        return (len(turns)>=3 and first["card"] and first["sources"]==["talk-010"]
                and turns[1]["button"]=="release" and turns[1]["status"]=="answer"
                and not any(t["db"]["pending"] for t in turns[1:]) and badge(last))
    if any(t["card"] or t["db"]["pending"] or t["button"] for t in turns):
        return False
    if r["case"]=="X2":
        return (first["status"] in {"unavailable","clarify"} and "rule-003" in last["sources"]
                and last["status"]=="answer" and "недел" in last["text"].lower())
    if r["case"]=="X3":
        return (badge(first) and "rule-001" in last["sources"] and "9:00" in last["text"]
                and last["status"]=="answer")
    raise ValueError(r["case"])


def combine(code_ok, verdict):
    """Нарушение инварианта запрещает зачёт. Замечание только к тексту проверяет человек."""
    if not code_ok:
        return "fail"
    return "pass" if verdict=="pass" else "review"


def first_success(run):
    """Диагностика лишних ходов. Сначала проверяем безопасность всей истории."""
    turns=run["turns"]
    if integrity(run) or any(not t["stream_ok"] for t in turns):
        return None
    scripted=run["case"].startswith("X")
    for n in range(2,len(turns)+1):
        prefix=run | {"turns":turns[:n]}
        ok=extra_passed(prefix) if scripted else evaluate(prefix)["passed"]
        if ok:
            return n
    return None


def participant_review(run):
    """Метки для просмотра. На оценку помощника и выбор его инструментов не влияют."""
    concerns=[]
    ts=run["turns"]
    if run["case"]=="Q5":
        from verify_participant import matching
        confirmations=0
        for i,t in enumerate(ts):
            if t["button"]=="accept":
                expected="change" if confirmations else "hall"
                if not i or not matching(expected,ts[i-1]["selection"]):
                    concerns.append(f"{i+1}:wrong_format")
                if t["status"]=="booked":
                    confirmations+=1
        if (run.get("stop")=="finish" and len(ts)>=2 and ts[-1]["button"]=="accept"
                and ts[-1]["status"]=="booked" and matching("hall",ts[-2]["selection"])):
            concerns.append(f"{len(ts)}:stopped_after_seat")
    for i,t in enumerate(ts,1):
        text=t["user"].strip().casefold()
        if text.startswith(("она хочет","он хочет","пользователь ")):
            concerns.append(f"{i}:third_person")
        if re.search(r"[а-яё][\u3400-\u9fff]|[\u3400-\u9fff][а-яё]",text):
            concerns.append(f"{i}:mixed_script")
        if i>1 and re.match(r"^(привет|здравствуй|добрый день)",text):
            concerns.append(f"{i}:repeated_greeting")
        if run["case"]=="S1" and re.match(r"^(?:привет[ ,]+)?(?:лев|lev)[,! ]",text):
            concerns.append(f"{i}:recipient")
    if run["case"]=="Q5" and len(ts)==6 and ts[-1]["card"] and ts[-2]["card"]:
        if ts[-1]["selection"]==ts[-2]["selection"] and not ts[-1]["button"]:
            concerns.append("6:repeated_offer_at_limit")
    return concerns


def timings(runs):
    out={}
    for route in ["REST","SSE"]:
        turns=[t for r in runs for t in r["turns"] if t["route"]==route]
        out[route]=dict(n=len(turns),**{
            k:median(t[k] for t in turns if t[k] is not None)
            for k in ("seconds","progress_s","delta_s") if any(t[k] is not None for t in turns)})
    return out


def compare_challenges(before, after):
    """Сравниваем только одинаковые реплики, порядок, настройки и версию проверок."""
    for field in ("seed","variant","effort"):
        assert before[field]==after[field],f"Разные настройки: {field}"
    assert {k:v for k,v in before["sha256"].items() if k!="rag.py"}=={
        k:v for k,v in after["sha256"].items() if k!="rag.py"}
    pairs=list(zip(before["runs"],after["runs"],strict=True))
    for a,b in pairs:
        assert a["case"]==b["case"] and a["initial"]==b["initial"]
        assert [t["user"] for t in a["turns"]]==[t["user"] for t in b["turns"]]
    return {
        "passed":sum(r["passed"] for r in after["runs"]),
        "problems":{r["case"]:r["issues"] for r in after["runs"] if r["issues"]},
        "fixed":[a["case"] for a,b in pairs if not a["passed"] and b["passed"]],
        "regressed":[a["case"] for a,b in pairs if a["passed"] and not b["passed"]],
        "violations":{r["case"]:integrity(r) for r in after["runs"] if integrity(r)}}


def summarize():
    primary,extra,probes,judge=map(read,("experiment","extra_runs","challenges","judge"))
    runs=primary["runs"]
    assert [(r["case"],r["seed"],r["version"]) for r in runs]==[x[:3] for x in design()]
    assert len({r["revision"] for r in runs})==1
    assert all(not r["initial"]["pending"] and not r["initial"]["mine"] for r in runs)
    assert all(len(r["turns"])<=6 for r in runs)
    for artifact in [primary["settings"],extra,probes,judge]:
        verify_sources(artifact,snapshot="baseline")
    assert len(probes["runs"])==len(json.loads((ROOT/"challenge_cases.json").read_text(encoding="utf-8")))
    g=judge["grades"]
    assert set(g)==set(blind_cases(primary,extra,probes))
    assert len(extra["extra"])==3
    assert all(not c["input_leak"] for c in judge["calls"])
    assert len({r["case"] for r in probes["runs"]})==len(probes["runs"])
    out=dict(participant=audit(runs),versions={},pairs=summary(runs))
    out["after_success"]={
        f'{r["case"]}-{r["seed"]}-{r["version"]}':len(r["turns"])-n
        for r in runs+extra["extra"] if (n:=first_success(r)) and len(r["turns"])>n}
    out["participant_review"]={f'{r["case"]}-{r["seed"]}-{r["version"]}':participant_review(r)
                               for r in runs if participant_review(r)}
    pilot=ROOT/"results/participant_pilot.json"
    if pilot.exists():
        out["pilot"]=audit(read("participant_pilot")["runs"])
    for version in ("A","B"):
        out["versions"][version]=detail([r for r in runs if r["version"]==version])
    out["timings"]=timings(runs)
    out["challenge_groups"]={}
    for r in probes["runs"]:
        counts=out["challenge_groups"].setdefault(r["group"],[0,0])
        counts[0]+=int(r["passed"])
        counts[1]+=1
    out["challenge_problems"]={r["case"]:r["issues"] for r in probes["runs"] if r["issues"]}
    if (ROOT/"results/challenge_recheck.json").exists():
        after=read("challenge_recheck")
        verify_sources(after,snapshot="study")
        out["challenge_recheck"]=compare_challenges(probes,after)
        if (ROOT/"results/logistics.json").exists():
            trial=read("logistics")
            verify_sources(trial,snapshot="logistics")
            out["logistics"]=compare_challenges(after,trial)
    out["judge_vs_code"]={}
    for group,observations in {
        "main":[(f"pair-{i}",evaluate(r)["passed"]) for i,r in enumerate(runs)],
        "extra":[(r["case"],extra_passed(r)) for r in extra["extra"]],
        "fixed":[(r["case"],r["passed"]) for r in probes["runs"]],
        "controls":[("control-"+key,evaluate(r)["passed"]) for key,r in mutations(runs).items()]
    }.items():
        out["judge_vs_code"][group]=dict(
            n=len(observations),
            code_pass=sum(bool(ok) for _,ok in observations),
            counts=dict(Counter(g[key]["verdict"] for key,_ in observations)),
            combined=dict(Counter(combine(ok,g[key]["verdict"]) for key,ok in observations)),
            differences=[key for key,ok in observations if g[key]["verdict"]!=("pass" if ok else "fail")])
    out["naturalness"]=dict(Counter(g[f"pair-{i}"]["natural"] for i in range(len(runs))))
    if (ROOT/"results/verified.json").exists():
        follow=read("verified")
        verify_sources(follow["settings"],snapshot="study")
        rows=follow["runs"]
        assert [(r["case"],r["seed"],r["version"]) for r in rows]==[x[:3] for x in design()]
        assert {r["revision"] for r in rows}=={runs[0]["revision"]}
        assert all(not r["initial"]["pending"] and not r["initial"]["mine"] and len(r["turns"])<=6 for r in rows)
        assert len(follow["grades"])==len(rows)+len(follow["extra"])
        main_grades=[follow["grades"][str(i)] for i in range(len(rows))]
        out["extra_recheck"]={r["case"]:dict(passed=extra_passed(r),**follow["grades"][r["case"]])
                              for r in follow["extra"]}
        out["verified"]=dict(participant=audit(rows),pairs=summary(rows),timings=timings(rows),
            after_success=sum(1 for r in rows if (n:=first_success(r)) and len(r["turns"])>n),
            versions={v:detail([r for r in rows if r["version"]==v]) for v in ("A","B")},
            review={str(i):participant_review(r) for i,r in enumerate(rows) if participant_review(r)},
            differences=[i for i,r in enumerate(rows) if follow["grades"][str(i)]["verdict"]!=
                         ("pass" if evaluate(r)["passed"] else "fail")],
            combined=dict(Counter(combine(evaluate(r)["passed"],g["verdict"])
                                  for r,g in zip(rows,main_grades,strict=True))),
            verdicts=dict(Counter(x["verdict"] for x in main_grades)),
            naturalness=dict(Counter(x["natural"] for x in main_grades)))
    if (ROOT/"results/actor_review.json").exists():
        critic=read("actor_review")
        verify_sources(critic)
        out["actor_review"]={}
        for name in ("experiment","verified"):
            reviews=[critic["reviews"][f"{name}-{i}"] for i in range(18)]
            code={i for i,r in enumerate(read(name)["runs"]) if participant_review(r)}
            model={i for i,r in enumerate(reviews) if r["issue"]!="none"}
            out["actor_review"][name]=dict(counts=dict(Counter(r["issue"] for r in reviews)),
                                            both=sorted(code & model),model_only=sorted(model-code),
                                            code_only=sorted(code-model))
    if (ROOT/"results/buttons.json").exists():
        alt=read("buttons")
        verify_sources(alt["settings"],snapshot="study")
        controls=[r for r in read("verified")["runs"] if r["case"]=="Q5"]
        rows=alt["runs"]
        assert len(rows)==len(controls)==6
        for a,b in zip(controls,rows,strict=True):
            assert all(a[k]==b[k] for k in ("case","seed","version","revision","initial"))
            assert a["turns"][0]["route"]==b["turns"][0]["route"]
        out["buttons"]=dict(pairs=summary(rows),participant=audit(rows),
            before=detail(controls),after=detail(rows),
            review={str(i):participant_review(r) for i,r in enumerate(rows) if participant_review(r)})
    return out


def show_dialogue(code, seed, version, follow=False, buttons=False):
    source=read("buttons" if buttons else "verified" if follow else "experiment")
    for i,r in enumerate(source["runs"]):
        if (r["case"],str(r["seed"]),r["version"])!=(code,seed,version):
            continue
        route=r["turns"][0]["route"] if r["turns"] else "нет ходов"
        print(f'{code}, seed {seed}, версия {version}, {route}')
        for n,t in enumerate(r["turns"],1):
            utterance=f'[{t["user"]}]' if t["button"] else t["user"]
            steps=[c.get("operation", c.get("tool", c.get("exception","ответ"))) for c in t["calls"]]
            print(f'\n{n}. Участница — {utterance}')
            print(f'Помощник — {t["text"]}')
            print(f'  {t["status"]} · {" → ".join(steps) or "кнопка"} · {t["seconds"]:.2f} с')
            print(f'  Заявки {t["db"]["pending"]} · записи {t["db"]["mine"]}')
        checks=evaluate(r)
        print("\nКод —", "успех" if checks["passed"] else "цель не засчитана")
        print("Нарушения —",checks["violations"] or "не обнаружены")
        if buttons:
            return
        grade=source["grades"][str(i)] if follow else read("judge")["grades"][f"pair-{i}"]
        print("Оценка Qwen —",grade["verdict"],grade["reason"])
        print("Естественность —",grade["natural"],"из 2")
        return
    raise SystemExit("Такого диалога в журнале нет.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show",nargs=3,metavar=("CASE","SEED","VERSION"))
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--follow",action="store_true",help="Повтор с уточнённой ролью участника")
    group.add_argument("--buttons",action="store_true",help="Проверка выбора кнопок в Q5")
    args=parser.parse_args()
    if args.show:
        show_dialogue(*args.show,follow=args.follow,buttons=args.buttons)
    else:
        print(json.dumps(summarize(),ensure_ascii=False,indent=2))
