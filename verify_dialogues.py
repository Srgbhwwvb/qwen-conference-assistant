"""Автономная сверка повторных серий и исходных наблюдений без вызова Qwen."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from audit_release import check_trace, transitions
from check_challenges import conditions
import check_guidance
import check_schedule
import check_conversations
from experiment_api import digest
from final_check import summary
from review_suite import FILES, design, load, preflight
from trial import settings, totals
import storage
import venue


def report(label, runs):
    rows = [t for r in runs for t in r["turns"]]
    print(label, sum(r["passed"] for r in runs), "/", len(runs), "реплик", len(rows), totals(rows))
    for r in runs:
        assert r["passed"] == (not r["issues"])
        if not r["passed"]:
            print(r["case"], r["issues"])
        mine = r.get("initial", {}).get("mine", {})
        for t in r["turns"]:
            check_trace(t)
            if t["db"]["mine"] != mine:
                assert t["button"] == "accept" and t["status"] in ("booked", "cancelled")
            mine = t["db"]["mine"]


def pilot(talks):
    snapshot = "results/schedule_initial_rag.txt"
    for name, cfg, cases in [
        ("schedule_initial", check_schedule.configuration(), check_schedule.CASES),
        ("schedule_initial_guidance", check_guidance.configuration(), check_guidance.CASES),
    ]:
        data = load("results/" + name + ".json")
        cfg["sha256"]["rag.py"] = digest([snapshot])[snapshot]
        assert data["settings"] == cfg
        assert list(cases) == [r["case"] for r in data["runs"]]
        for r in data["runs"]:
            for (message, kind), row in zip(cases[r["case"]], r["turns"], strict=True):
                assert row["user"] == message
                ok = (check_schedule.matches(row, kind, talks) if name == "schedule_initial"
                      else check_guidance.check(kind, row, talks))
                assert ok or not r["passed"]
        report(name, data["runs"])
    snapshot = "results/map_pilot_rag.txt"
    expected = settings(*FILES)
    expected["sha256"]["rag.py"] = digest([snapshot])[snapshot]
    data = load("results/map_pilot.json")
    assert data["settings"] == expected
    expected_cases = [code for code, _, _ in design()][:len(data["runs"])]
    assert [r["case"] for r in data["runs"]] == expected_cases
    assert {r["case"] for r in data["runs"] if not r["passed"]} == {"Q4", "Q6"}
    report("Незавершённый прогон до разделения инструментов", data["runs"])


def earlier_conversations(talks, name, snapshot):
    data = load(f"results/{name}.json")
    cfg = check_conversations.configuration()
    cfg["sha256"]["rag.py"] = digest([snapshot])[snapshot]
    assert data["settings"] == cfg
    assert [r["case"] for r in data["runs"]] == list(check_conversations.CASES)
    for r in data["runs"]:
        steps = check_conversations.CASES[r["case"]]
        assert len(steps) == len(r["turns"])
        for row, step in zip(r["turns"], steps):
            assert row["user"] == step["message"]
            assert not check_conversations.problems(row, step, talks) or not r["passed"]
    report(name, data["runs"])


def old_suite(db, talks, name="schedule_review", snapshot=None):
    data = load(f"results/{name}.json")
    cfg = settings(*FILES)
    if snapshot:
        cfg["sha256"]["rag.py"] = digest([snapshot])[snapshot]
    assert data["settings"] == cfg and data["preflight"] == preflight()
    assert data["summary"] == summary(data["runs"])
    baseline = load("results/before_guidance.json")["runs"]
    revision = db.execute("SELECT revision FROM edition").fetchone()[0]
    for (code, stream, spec), r, old in zip(design(), data["runs"], baseline, strict=True):
        assert code == r["case"] == old["case"] and r["revision"] == revision
        assert all(r[k] == v for k, v in spec.items())
        assert all(r[k] == v for k, v in totals(r["turns"]).items())
        assert all(t["route"] == ("SSE" if stream else "REST") for t in r["turns"])
        for a, b in zip(old["turns"], r["turns"]):
            assert all(a[k] == b[k] for k in ("actor", "chat", "route", "user", "button"))
        if r["passed"]:
            transitions(r, talks, db)
        if r["passed"] != old["passed"]:
            print(code, "изменился исход", old["passed"], "→", r["passed"])
    for letter in "QSFR":
        report(letter, [r for r in data["runs"] if r["case"].startswith(letter)])


def diagnostics():
    data = load("results/schedule_regression.json")
    assert data["settings"] == settings("regression.py", "final_check.py", "challenge_cases.json",
                                        "check_challenges.py", "evaluator.py")
    runs = data["runs"]
    specs = load("challenge_cases.json")
    assert [r["case"] for r in runs] == ["D1", "D2", "D3", "D4"] + [s["id"] for s in specs]
    for spec, r in zip(specs, runs[4:], strict=True):
        assert [t["user"] for t in r["turns"]] == spec["messages"]
        visible = "\n".join(t["text"] + t.get("discarded", "") for t in r["turns"])
        assert set(conditions(spec, r | {"visible": visible})) <= set(r["issues"])
    report("Диагностика", runs)


if __name__ == "__main__":
    with TemporaryDirectory() as d, patch.object(storage, "DATABASE", Path(d) / "audit.db"):
        storage.prepare()
        with storage.connect() as db:
            talks = venue.talks(db)
            pilot(talks)
            for version, snapshot in [("first", "results/first_dialogues_rag.txt"),
                                      ("before_owner", "results/before_owner_rag.txt")]:
                earlier_conversations(talks, version + "_conversations", snapshot)
                old_suite(db, talks, version + "_review", snapshot)
            old_suite(db, talks)
        diagnostics()
