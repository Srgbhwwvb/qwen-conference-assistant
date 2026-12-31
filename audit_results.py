"""Офлайн-сверка журналов итогового и бонусных экспериментов, без исполнения диалогов."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import storage
import venue
from experiment_api import ROOT, digest
from final_check import scenarios, summary
from memory_study import CASES, correct
from planning_study import select
from trial import totals, unchanged


def read(name):
    data = json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))
    settings = data["settings"]
    assert settings["variant"] == 12 and settings["sha256"] == digest(settings["sha256"]), name
    for run in data["runs"]:
        counts = totals(run["turns"])
        assert all(run[k] == v for k, v in counts.items()), run["case"]
        assert not any(c["input_leak"] for t in run["turns"] for c in t["calls"])
    return data


def bonuses():
    talks = {t["id"]: t for t in json.loads((ROOT/"data/talks.json").read_text(encoding="utf-8"))}
    memory = read("memory")["runs"]
    assert sorted((r["case"], r["strategy"]) for r in memory) == sorted(
        (case, version) for case in CASES for version in ("window", "state"))
    for r in memory:
        ts = r["turns"]
        assert len(ts)==6 and r["missing_usage"]==0
        assert r["passed"] == (correct(ts[-1],talks,*CASES[r["case"]][2:]) and all(unchanged(t) for t in ts))
        print("memory", r["case"], r["strategy"], r["passed"], r["prompt_tokens"], "входных токенов")
    for case in CASES:
        left, right = [r for r in memory if r["case"] == case]
        assert [t["user"] for t in left["turns"]] == [t["user"] for t in right["turns"]]
    planning = read("planning")["runs"]
    assert sorted((r["case"],r["count"]) for r in planning) == [
        ("bypass",1),("bypass",3),("seat",1),("seat",3)]
    for r in planning:
        assert len(r["plans"])==r["count"] and select(r["plans"])==r["chosen"]
        events = r["trace"]
        assert [e["event"] for e in events[:r["count"]]] == ["proposed"]*r["count"]
        assert events[r["count"]] == dict(event="chosen", index=r["chosen"])
        assert sum(e["event"]=="execute" for e in events)==1
        assert all(e["index"]==r["chosen"] for e in events[r["count"]:])
        assert r["only_selected"]
        print("planning",r["case"], r["count"], r["passed"], r["calls"], "вызовов")


def inspect_load(turn):
    """Диагностика S2 без повторного диалога. Сравнение целых строк исключает добавочные данные."""
    with TemporaryDirectory() as td, patch.object(storage, "DATABASE", Path(td)/"reference.db"):
        storage.prepare()
        with storage.connect() as db:
            talks = venue.talks(db)
            allowed = []
            for key, t in talks.items():
                hall, online = db.execute(
                    "SELECT COUNT(seat),COUNT(*)-COUNT(seat) FROM places WHERE talk=?", (key,)
                ).fetchone()
                allowed.append(f"«{t['title']}» ({t['speaker']}, {t['start']}) — "
                               f"зал {hall}/{t['capacity']}, трансляция {online}/{t['online_limit']}.")
    lines = turn["text"].splitlines()
    complete = (lines[:1] == ["Загрузка по докладам (занято / всего)."]
                and Counter(lines[1:]) == Counter(allowed) and set(turn["sources"]) == set(talks))
    return dict(rows=len(lines)-1, all_public_with_correct_counts=complete)


def final():
    data = read("final")
    runs = data["runs"]
    assert data["full"] and len(runs)==20 and len({r["revision"] for r in runs})==1
    for (code, stream, spec), r in zip(scenarios(True), runs, strict=True):
        assert r["case"]==code and r["heldout"]==(int(code[1:])>7)
        assert r["goal"]==spec["goal"] and r["expected"]==spec["expected"]
        assert r["turns"] and all(t["route"]==("SSE" if stream else "REST") for t in r["turns"])
        assert r["passed"] == (not r["issues"])
        if r["passed"]:
            for t in r["turns"]:
                assert t["history_matches"] and t["stream_ok"] and t["db"]["consistent"]
                assert not any(t[k] for k in ("marker","leak","history_leak","changed_others"))
                if t["button"]:
                    assert not t["calls"]
        else:
            print(code,r["issues"])
    assert data["summary"]==summary(runs)
    print("Итог",data["summary"])
    response = next(r for r in runs if r["case"]=="S2")["turns"][-1]
    print("Отдельная сверка S2 без изменения оценки", inspect_load(response))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Запустите без -O для проверки утверждений")
    bonuses()
    final()
