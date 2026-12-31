"""Проверки выборки и расчёта метрик без загрузки BGE и реранкера."""
import hashlib
import json
from pathlib import Path

import pytest

from compare_search import load_data
from search_lab import HEAVY, LIGHT, choose, load_cases, paired, scores, summary

ROOT = Path(__file__).parent


def test_single_and_multiple_labels():
    row = dict(sources=["b", "c"], results={"rank": {"ids": ["a", "b", "d", "e", "f", "c"]}})
    assert scores(row, "rank") == dict(hit1=0, hit5=1, mrr5=.5, recall5=.5, all5=0, hit10=1)
    row["sources"] = ["c"]
    assert scores(row, "rank")["mrr5"] == 0


def test_selection_and_grouped_bootstrap():
    table = {"a": dict(mrr5=.91, p50_ms=5), "b": dict(mrr5=.915, p50_ms=90)}
    assert choose(table, ("a", "b")) == "a"
    table["b"]["mrr5"] = .94
    assert choose(table, ("a", "b")) == "b"
    pairs = [dict(sources=["x"], results={"a": {"ids": ["x"]}, "b": {"ids": []}}),
             dict(sources=["x"], results={"b": {"ids": ["x"]}, "a": {"ids": []}})]
    assert paired(pairs, "a", "b") == dict(delta=0, ci95=[0, 0])


def test_reproduce_saved_experiment(monkeypatch):
    monkeypatch.delenv("CONFERENCE_SEED", raising=False)
    variant, revision, talks, rules = load_data()
    known = set(talks) | set(rules)
    cases = load_cases(known, variant)
    output = json.loads((ROOT / "results/search_extended.json").read_text(encoding="utf-8"))
    assert output["cases_sha256"] == hashlib.sha256((ROOT / "search_cases.json").read_bytes()).hexdigest()
    assert output["revision"] == revision and output["variant"] == variant
    assert len(cases) == len(output["rows"]) == 160
    groups = {"dev": set(), "test": set()}
    for row, expected in zip(output["rows"], cases, strict=True):
        assert tuple(row[k] for k in ("split", "kind", "query", "sources")) == expected
        if row["split"] in groups:
            groups[row["split"]].update(row["sources"])
        for ranking in row["results"].values():
            assert len(ranking["ids"]) == len(set(ranking["ids"])) <= 10
            assert set(ranking["ids"]) <= known and ranking["ms"] >= 0
    assert groups["dev"].isdisjoint(groups["test"])
    assert groups["dev"] | groups["test"] == known

    for split, table in output["tables"].items():
        rows = [r for r in output["rows"] if r["split"] == split or
                (r["split"] == "test" and r["kind"] == split)]
        assert len(rows) == output["n"][split]
        for name, saved in table.items():
            assert summary(rows, name) == pytest.approx(saved)
    dev = output["tables"]["dev"]
    fast, heavy = choose(dev, LIGHT), choose(dev, HEAVY)
    assert (fast, heavy) == (output["fast"], output["heavy"])
    test = [r for r in output["rows"] if r["split"] == "test"]
    diff = paired(test, fast, heavy)
    assert diff["ci95"] == pytest.approx(output["paired"]["ci95"])
    assert diff["delta"] == pytest.approx(output["paired"]["delta"])
    recall = output["tables"]["test"]
    assert output["enable_heavy"] == (diff["delta"] >= .03 and diff["ci95"][0] > 0 and
                                      recall[heavy]["recall5"] >= recall[fast]["recall5"])
