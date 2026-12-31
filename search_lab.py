"""Воспроизводимое сравнение поиска. Ни один ранжировщик не получает разметку."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from bge_experiment import BGE
from compare_search import bigram_terms, centroids, load_data, unit
from reranker import Reranker
from retrieval import BM25, Hit, best_per_source, fuse, passages, rule_sentences
import search_e5

ROOT = Path(__file__).parent
LIGHT = ("e5_rrf", "e5_weighted", "e5_linear")
HEAVY = ("bge_mean", "bge_rrf", "bge_linear", "e5_cross", "bge_cross")


def load_cases(source_ids, variant):
    data = json.loads((ROOT / "search_cases.json").read_text(encoding="utf-8"))
    seen = set()
    rows = []
    for group in data["groups"]:
        sid = group["source"]
        if sid in seen or group["split"] not in ("dev", "test"):
            raise ValueError("Повтор источника или неизвестное разбиение")
        seen.add(sid)
        for kind in ("direct", "indirect"):
            rows.append((group["split"], kind, group[kind], [sid]))
    if data["variant"] != variant or seen != source_ids:
        raise ValueError("Проверьте соответствие выборки набору конференции")
    for item in data["multi"]:
        if len(set(item["sources"])) != 2 or not set(item["sources"]) <= seen:
            raise ValueError("У составного вопроса должны быть два разных источника")
        rows.append(("multi", "multi", item["query"], item["sources"]))
    known = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))["search"]
    queries = {row[2].strip().casefold() for row in rows}
    if not all(queries) or len(queries) != len(rows) or queries & {r["query"].casefold() for r in known}:
        raise ValueError("Пустой или повторённый вопрос")
    return rows


def linear(lexical, vector):
    """Равные веса после min-max по документам. Нет совпадения BM25 — ноль."""
    if not lexical:
        return vector
    if not vector:
        return lexical
    high = lexical[0].score
    low = vector[-1].score
    span = max(vector[0].score - low, 1e-12)
    lex = {h.source: h for h in lexical}
    result = []
    for h in vector:
        v = (h.score - low) / span
        l = lex[h.source].score / high if h.source in lex else 0
        text = lex[h.source].text if l > v else h.text
        result.append(Hit(h.source, text, (v + l) / 2))
    return sorted(result, key=lambda h: (-h.score, h.source))


def weighted(lexical, vector):
    """RRF с удвоенным вкладом векторного ранга."""
    top = fuse(lexical, vector)
    bonus = {h.source: 1 / (10 + i) for i, h in enumerate(vector[:20], 1)}
    hits = [Hit(h.source, h.text, h.score + bonus.get(h.source, 0)) for h in top]
    return sorted(hits, key=lambda h: -h.score)


class Indexes:
    def __init__(self, talks, rules):
        self.rules = rules
        chunks = tuple(passages(talks, rules))
        self.lexical = BM25(chunks)
        self.bigrams = BM25(chunks, tokenize=bigram_terms)
        self.parts = chunks + tuple(rule_sentences(rules))
        self.bge = BGE(ROOT / "encoder/bge-m3")
        rows = [next(self.bge.split(text, ""))[1] for _, text in self.parts]
        self.matrix = self.bge.embed(rows)
        self.keys, self.centers = centroids([k for k, _ in self.parts], self.matrix)
        self.cross = Reranker()

    def vector(self, query):
        return best_per_source(
            Hit(key, self.rules.get(key, text), score)
            for key, text, score in search_e5.search(self.parts, query)
        )

    def bge_mean(self, query):
        ids = next(self.bge.split(query, ""))[1]
        q = unit(self.bge.embed([ids])[0])
        fragments = best_per_source(
            Hit(k, self.rules.get(k, t), float(s))
            for (k, t), s in zip(self.parts, self.matrix @ q, strict=True)
        )
        best = {h.source: h.text for h in fragments}
        return best_per_source(Hit(k, best[k], float(s)) for k, s in
                               zip(self.keys, self.centers @ q, strict=True))

    def search(self, query):
        ranks, elapsed = {}, {}

        def run(name, fn, *deps):
            start = perf_counter()
            hits = fn(*(ranks[key] for key in deps))
            elapsed[name] = (perf_counter() - start) * 1000 + sum(elapsed[key] for key in deps)
            ranks[name] = hits

        run("bm25", lambda: self.lexical.search(query))
        run("e5", lambda: self.vector(query))
        run("bge_mean", lambda: self.bge_mean(query))
        for short, key in [("e5", "e5"), ("bge", "bge_mean")]:
            run(short + "_rrf", fuse, "bm25", key)
            run(short + "_linear", linear, "bm25", key)
            run(short + "_cross", lambda hits: self.cross(query, hits[:10]), short + "_rrf")
        run("e5_weighted", weighted, "bm25", "e5")
        # Дополнительная абляция не меняет список кандидатов в основном сравнении.
        run("bm25_pairs", lambda: self.bigrams.search(query))
        run("e5_pairs", fuse, "bm25_pairs", "e5")
        return {key: {"ids": [h.source for h in hits[:10]], "ms": round(elapsed[key], 4)}
                for key, hits in ranks.items()}


def scores(row, name):
    ids, expected = row["results"][name]["ids"], set(row["sources"])
    ranks = [i for i, sid in enumerate(ids, 1) if sid in expected]
    rank = min(ranks, default=100)
    found = sum(r <= 5 for r in ranks)
    return dict(hit1=int(rank == 1), hit5=int(rank <= 5), mrr5=1/rank if rank <= 5 else 0,
                recall5=found / len(expected), all5=int(found == len(expected)),
                hit10=int(rank <= 10))


def summary(rows, name):
    metrics = [scores(r, name) for r in rows]
    times = [r["results"][name]["ms"] for r in rows]
    return {**{k: mean(m[k] for m in metrics) for k in metrics[0]},
            "p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def choose(table, family):
    # При разнице MRR до 0,01 оставляем более быстрый вариант.
    top = max(table[m]["mrr5"] for m in family)
    return min((m for m in family if table[m]["mrr5"] >= top - .01),
               key=lambda m: table[m]["p50_ms"])


def paired(rows, baseline, candidate):
    """Парный bootstrap по источникам, две формулировки остаются вместе."""
    by_source = defaultdict(list)
    for r in rows:
        by_source[r["sources"][0]].append(scores(r, candidate)["mrr5"] - scores(r, baseline)["mrr5"])
    deltas = np.array([mean(group) for group in by_source.values()])
    boot = np.random.default_rng(42).choice(deltas, size=(10000, len(deltas))).mean(axis=1)
    return dict(delta=float(deltas.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())


def evaluate():
    variant, revision, talks, rules = load_data()
    cases = load_cases(set(talks) | set(rules), variant)
    index = Indexes(talks, rules)
    index.search("Программа конференции")
    rows = []
    for i, (split, kind, query, sources) in enumerate(cases, 1):
        results = index.search(query)
        rows.append(dict(split=split, kind=kind, query=query, sources=sources, results=results))
        if i % 20 == 0:
            print("Запросов", i, flush=True)
    sections = {s: [r for r in rows if r["split"] == s] for s in ("dev", "test", "multi")}
    for kind in ("direct", "indirect"):
        sections[kind] = [r for r in sections["test"] if r["kind"] == kind]
    tables = {s: {k: summary(part, k) for k in rows[0]["results"]} for s, part in sections.items()}
    fast, heavy = choose(tables["dev"], LIGHT), choose(tables["dev"], HEAVY)
    diff = paired(sections["test"], fast, heavy)
    use_heavy = (diff["delta"] >= .03 and diff["ci95"][0] > 0 and
                 tables["test"][heavy]["recall5"] >= tables["test"][fast]["recall5"])
    return dict(variant=variant, revision=revision, cases_sha256=hashlib.sha256(
        (ROOT / "search_cases.json").read_bytes()).hexdigest(),
        n={s: len(part) for s, part in sections.items()}, tables=tables, fast=fast, heavy=heavy,
        paired=diff, enable_heavy=use_heavy, rows=rows,
        exploratory={c: paired(sections["test"], b, c) for b, c in
                     [(fast, "bge_mean"), ("bm25", "bm25_pairs"), ("e5_rrf", "e5_pairs")]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate()
    print({k: v for k, v in result.items() if k not in ("tables", "rows")})
    for name, data in result["tables"]["test"].items():
        print(name, {k: round(v, 4) for k, v in data.items()})
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

