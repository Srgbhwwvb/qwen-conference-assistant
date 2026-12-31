"""Парные эксперименты с ранжированием. Не меняют настройки работающего чата."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import re
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata
from unittest.mock import patch

import numpy as np

import fetch_encoder
import retrieval
import search_e5
import storage
import venue


ROOT = Path(__file__).parent
BASE_TERMS = retrieval.terms


def bigram_terms(text):
    """Униграммы и соседние пары лемм. Пропуски и пунктуация разрывают пару."""
    words = BASE_TERMS(text)
    previous = None
    for token in re.findall(r"[^\W_]+|[^\w \t]|_", unicodedata.normalize("NFKC", text)):
        current = BASE_TERMS(token)
        if not current:
            previous = None
            continue
        if previous:
            words.append((previous, current[0]))
        previous = current[0]
    return words


def document_views(talks, rules):
    """Одинаковый состав полей у всех моделей. Меняем только разбиение."""
    current = tuple(retrieval.passages(talks, rules)) + tuple(retrieval.rule_sentences(rules))
    full = sorted(rules.items())
    sentences = []
    for key, text in full:
        sentences.extend((key, s) for s in split_sentences(text))
    for key, row in sorted(talks.items()):
        title = row["title"]
        intro = ". ".join(row[k] for k in ("speaker", "track", "abstract") if row[k])
        body = intro + "\n" + row["thesis"]
        full.append((key, title + "\n" + body))
        sentences.extend((key, title + "\n" + s) for s in split_sentences(body))
    return {"current": current, "sentences": tuple(sentences), "whole": tuple(full)}


def split_sentences(text):
    for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()):
        if s.strip():
            yield s.strip()


def load_data():
    variant = json.loads((ROOT / "data/variant.json").read_text(encoding="utf-8"))
    if storage.variant_number() != variant:
        raise ValueError("Для сравнения нужен личный набор. Выполните unset CONFERENCE_SEED")
    with TemporaryDirectory() as folder, patch.object(storage, "DATABASE", Path(folder) / "check.db"):
        storage.prepare()
        with storage.connect() as db:
            talks = venue.talks(db)
            rules = dict(db.execute("SELECT id,body FROM documents"))
            revision = db.execute("SELECT revision FROM edition").fetchone()[0]
    return variant, revision, talks, rules


def cases_for(talks):
    cases = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))["search"]
    official = [(item["query"], {item["source"]}) for item in cases]
    # Отдельная диагностика терминов. У всех одноимённых докладов один запрос.
    by_title = defaultdict(set)
    for key, row in talks.items():
        if len(BASE_TERMS(row["title"])) >= 2:
            by_title[row["title"]].add(key)
    return official, sorted(by_title.items())


def evaluate(cases, rankings):
    """Метрики по уникальным документам. У каждого вопроса свой набор эталонов."""
    rows = []
    for (query, expected), hits in zip(cases, rankings, strict=True):
        ids = [hit.source for hit in hits[:5]]
        if not expected or len(ids) != len(set(ids)):
            raise ValueError("Пустой эталон или повтор источника")
        rank = next((i for i, key in enumerate(ids, 1) if key in expected), None)
        rows.append(dict(query=query, expected=sorted(expected), ids=ids, rank=rank,
                         recall5=len(expected.intersection(ids)) / len(expected)))
    return {
        "n": len(rows),
        "hit@1": mean(r["rank"] == 1 for r in rows),
        "hit@5": mean(r["rank"] is not None for r in rows),
        "mrr@5": mean(1 / r["rank"] if r["rank"] else 0 for r in rows),
        "recall@5": mean(r["recall5"] for r in rows),
        "rows": rows,
    }


def lexical(chunks, queries, pairs):
    # Только в этом однопоточном эксперименте подменяем функцию токенизации.
    # В обеих ветках используется рабочая реализация BM25 без изменения параметров.
    context = patch.object(retrieval, "terms", bigram_terms) if pairs else nullcontext()
    with context:
        index = retrieval.BM25(chunks)
        return [index.search(q) for q in queries]


def combine(left, right):
    return [retrieval.fuse(a, b) for a, b in zip(left, right, strict=True)]


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def centroids(sources, matrix):
    """Один нормированный вектор на документ, все фрагменты равноправны."""
    groups = defaultdict(list)
    for key, row in zip(sources, matrix, strict=True):
        groups[key].append(row)
    return list(groups), unit(np.stack([np.mean(rows, axis=0) for rows in groups.values()]))


def rank_vectors(sources, matrix, query):
    scores = matrix @ query
    return retrieval.best_per_source(
        retrieval.Hit(key, "", float(score)) for key, score in zip(sources, scores, strict=True)
    )


def dense(encoder, pieces, queries, *, e5, measured):
    doc_prefix, query_prefix = ("passage: ", "query: ") if e5 else ("", "")
    start = perf_counter()
    sources, rows = [], []
    for key, text in pieces:
        for _, ids in encoder.split(text, doc_prefix):
            sources.append(key)
            rows.append(ids)
    matrix = encoder.embed(rows)
    build = perf_counter() - start
    if not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4):
        raise ValueError("Некорректные векторы")
    rankings, timings, query_vectors = [], [], []
    for query in queries:
        start = perf_counter()
        ids = [tokens for _, tokens in encoder.split(query, query_prefix)]
        vector = unit(encoder.embed(ids).mean(axis=0))
        rankings.append(rank_vectors(sources, matrix, vector))
        timings.append((perf_counter() - start) * 1000)
        query_vectors.append(vector)
    info = dict(pieces=len(pieces), vectors=len(rows), longest=max(map(len, rows)),
                build_seconds=round(build, 3), median_query_ms=round(median(timings[:measured]), 3))
    return rankings, info, (sources, matrix, query_vectors)


def compare(include_bge=False, folder=None):
    variant, revision, talks, rules = load_data()
    official, titles = cases_for(talks)
    queries = [q for q, _ in official + titles]
    n = len(official)
    result = {
        "variant": variant, "dataset_revision": revision, "e5": fetch_encoder.BASE,
        "settings": {"k": 5, "k1": 1.2, "b": 0.75, "rrf_constant": 10, "rrf_depth": 20},
        "timing": "CPU, векторизация запроса и ранжирование, только examples.json, без HTTP и загрузки модели",
        "official": {}, "titles": {}, "index": {},
    }

    def save(name, rankings, with_titles=False):
        result["official"][name] = evaluate(official, rankings[:n])
        if with_titles:
            result["titles"][name] = evaluate(titles, rankings[n:])

    chunks = tuple(retrieval.passages(talks, rules))
    uni = lexical(chunks, queries, False)
    pairs = lexical(chunks, queries, True)
    save("bm25", uni, True)
    save("bm25+pairs", pairs, True)
    views = document_views(talks, rules)
    models = {"e5": search_e5._encoder(search_e5._revision())}
    if include_bge:
        from bge_experiment import BGE, BASE
        models["bge"] = BGE(folder or ROOT / "encoder/bge-m3")
        result["bge"] = BASE
    for model, encoder in models.items():
        for view, pieces in views.items():
            name = model + "_" + view
            current = view == "current"
            ranks, info, vectors = dense(encoder, pieces, queries if current else queries[:n],
                                         e5=model == "e5", measured=n)
            result["index"][name] = info
            save(name, ranks, current)
            save("rrf_" + name, combine(uni[:len(ranks)], ranks), current)
            if current:
                save("rrf_pairs_" + name, combine(pairs, ranks), True)
                sources, matrix, query_vectors = vectors
                keys, means = centroids(sources, matrix)
                averaged = [rank_vectors(keys, means, v) for v in query_vectors[:n]]
                save(model + "_mean", averaged)
                save("rrf_" + model + "_mean", combine(uni[:n], averaged))
            print(name, info, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bge", action="store_true", help="Добавить BGE-M3, первый запуск скачивает около 587 МБ")
    parser.add_argument("--bge-dir", type=Path, help="Каталог с весами BGE-M3")
    parser.add_argument("--output", type=Path, help="Сохранить сводку и позиции в JSON")
    args = parser.parse_args()
    result = compare(args.bge, args.bge_dir)
    for group in ("official", "titles"):
        print(group, "N, Hit@1, Hit@5, MRR@5, Recall@5")
        for name, summary in result[group].items():
            print(f"{name:25} {summary['n']:2} {summary['hit@1']:.3f} {summary['hit@5']:.3f}"
                  f" {summary['mrr@5']:.3f} {summary['recall@5']:.3f}")
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
