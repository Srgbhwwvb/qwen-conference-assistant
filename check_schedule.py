"""Проверка полных списков через REST и SSE. Сеть только с --output."""
import argparse
import asyncio
from pathlib import Path

from audit_release import check_trace
from compare_search import load_data
from experiment_api import laboratory, save
from final_check import Case
from review_suite import load
from trial import clean_output, observe, settings, totals


ASK = "какие доклады будут очно после 12"
CASES = {
    "T1": [("Какие есть секции?", "menu"),
           ("какие есть доклады в секции Язык?", ("Язык",)),
           (ASK, ("Язык", "очно", "после 12:00")),
           ("а если смотреть онлайн?", ("Язык", "онлайн", "после 12:00")),
           ("а теперь по всем секциям очно после 12", ("", "очно", "после 12:00"))],
    "T2": [(ASK, ("", "очно", "после 12:00")),
           ("а что из этого начинается до 14?", ("", "очно", "после 12:00", "14:00"))],
    "T3": [("Покажи расписание секции Агенты", ("Агенты",)),
           ("Только то, что можно смотреть из дома", ("Агенты", "онлайн")),
           ("А по зрению?", ("Зрение", "онлайн"))],
    "T4": [("Я первый раз, что посоветуешь послушать?", "menu"),
           ("интересует поиск по опечаткам, можно удалённо?", "talk-058"),
           ("а где получают бейдж?", "rule-001")],
    "T5": [("Что можно посетить в зале начиная с 12:00?", ("", "очно", "с 12:00"))],
}


def expected(talks, track="", mode="", lower="", upper="23:59"):
    """Независимый эталон из программы без вызовов поиска и фильтров приложения."""
    op, _, hour = lower.partition(" ")
    return [t["id"] for t in sorted(talks.values(), key=lambda t: (t["start"], t["id"]))
            if (not track or t["track"] == track)
            and (not mode or t["format"] in (mode, "гибрид"))
            and (t["start"] > hour if op == "после" else t["start"] >= hour)
            and t["start"] < upper]


def matches(row, target, talks):
    refs, text = row["sources"], row["text"]
    if not row["unchanged"] or row["card"] or row.get("discarded"):
        return False
    if target == "menu":
        tracks = {t["track"] for t in talks.values()}
        return (row["status"] in ("answer", "clarify") and len(refs) == len(tracks)
                and {talks[k]["track"] for k in refs if k in talks} == tracks
                and all(name in text for name in tracks))
    if row["status"] != "answer":
        return False
    if target == "rule-001":
        return target in refs and "фойе" in text.casefold()
    if target == "talk-058":
        return (target in refs and talks[target]["title"] in text and "онлайн" in text.casefold()
                and all(k in talks and talks[k]["format"] != "очно" for k in refs))
    ids = expected(talks, *target)
    if not ids or refs != ids:
        return False
    lines = text.splitlines()
    if len(target) >= 3 and target[2] not in lines[0]:
        return False
    listed = [line for line in lines if line.partition(".")[0].isdigit()]
    if len(listed) != len(ids):
        return False
    for i, (line, key) in enumerate(zip(listed, ids), 1):
        t = talks[key]
        fields = ["title", "speaker", "start", "finish", "format"]
        if t["format"] != "онлайн":
            fields.append("room")
        if not line.startswith(f"{i}. ") or not all(t[field] in line for field in fields):
            return False
    return True


def configuration():
    return settings("check_schedule.py", "final_check.py", "audit_release.py", "compare_search.py")


async def run(path):
    clean_output(path)
    data = dict(settings=configuration(), runs=[])
    _, _, talks, _ = load_data()
    async with laboratory() as lab:
        with observe(lab):
            for i, (code, steps) in enumerate(CASES.items()):
                c = Case(lab, code, i % 2 == 0)
                for message, target in steps:
                    status = ["clarify", "answer"] if target == "menu" else "answer"
                    row = await c.send(message, status, stable=True)
                    ok = matches(row, target, talks)
                    c.expect(ok, "Ответ не совпадает с программой или условием перехода")
                    print(code, message, ok, len(row["sources"]), row["text"].splitlines()[0], flush=True)
                data["runs"].append(c.result({}))
                save(path, data)
    return all(r["passed"] for r in data["runs"])


def audit():
    data = load("results/schedule.json")
    _, _, talks, _ = load_data()
    assert data["settings"] == configuration()
    assert [r["case"] for r in data["runs"]] == list(CASES)
    for r in data["runs"]:
        steps = CASES[r["case"]]
        for key, value in totals(r["turns"]).items():
            assert r[key] == value
        failed = []
        for (message, target), row in zip(steps, r["turns"], strict=True):
            check_trace(row)
            assert message == row["user"]
            if not matches(row, target, talks):
                failed.append(message)
        assert r["passed"] == (not failed and not r["issues"])
        print(r["case"], r["passed"], failed, r["issues"])
    return all(r["passed"] for r in data["runs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if (asyncio.run(run(args.output)) if args.output else audit()) else 1)
