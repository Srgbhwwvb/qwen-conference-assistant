"""Локальная проверка поиска по examples.json в изолированной временной БД."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

import agent
import app
import fetch_encoder
import storage
import venue
from contracts import SearchQuery


ROOT = Path(__file__).parent
METHODS = ("lexical", "vector", "hybrid")


def metrics(rows):
    ranks = [r["rank"] for r in rows]
    times = [r["ms"] for r in rows]
    return {
        "n": len(rows),
        "hit@1": mean(r == 1 for r in ranks),
        "hit@5": mean(r is not None and r <= 5 for r in ranks),
        "mrr@5": mean(1 / r if r and r <= 5 else 0 for r in ranks),
        "mean_ms": mean(times),
        "median_ms": median(times),
    }


def evaluate():
    cases = json.loads((ROOT / "examples.json").read_text(encoding="utf8"))["search"]
    variant = json.loads((ROOT / "data/variant.json").read_text(encoding="utf8"))
    if storage.variant_number() != variant:
        raise ValueError("Для сравнения нужен личный набор. Выполните unset CONFERENCE_SEED")

    with TemporaryDirectory() as folder, patch.object(storage, "DATABASE", Path(folder) / "eval.db"):
        with TestClient(app.app) as client:
            with storage.connect() as db:
                talks = venue.talks(db)
                rules = dict(db.execute("SELECT id,body FROM documents"))
                revision = db.execute("SELECT revision FROM edition").fetchone()[0]
            sources = set(talks) | set(rules)
            if any(case["source"] not in sources for case in cases):
                raise ValueError("Ожидаемый документ отсутствует в данных")

            # Строим оба индекса без обращения к HTTP-маршруту и без тестовых запросов.
            warmup = SearchQuery(query="Программа конференции", method="hybrid")
            start = perf_counter()
            agent.rank_sources(warmup, talks, rules)
            warmup_ms = (perf_counter() - start) * 1000
            client.headers["Authorization"] = "Bearer demo-ira"
            client.get("/program").raise_for_status()
            rows = []
            for i, case in enumerate(cases):
                # Чередуем порядок трёх методов, не меняя сами запросы.
                shift = i % len(METHODS)
                for method in METHODS[shift:] + METHODS[:shift]:
                    body = {"query": case["query"], "method": method, "k": 5}
                    start = perf_counter()
                    response = client.post("/search", json=body)
                    ms = (perf_counter() - start) * 1000
                    response.raise_for_status()
                    ids = response.json()["ids"]
                    if len(ids) > 5 or len(set(ids)) != len(ids) or set(ids) - sources:
                        raise ValueError(f"Некорректная выдача для {method}, запрос {i+1}")
                    expected = case["source"]
                    rank = ids.index(expected) + 1 if expected in ids else None
                    rows.append(dict(**body, expected=expected, ids=ids, rank=rank, ms=round(ms, 4)))

    files = ("agent.py", "retrieval.py", "search_e5.py", "app.py", "evaluate_search.py",
             "requirements.txt", "examples.json")
    return {
        "variant": variant,
        "dataset_revision": revision,
        "sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
        "encoder": fetch_encoder.BASE,
        "runtime": f"Python {platform.python_version()}, {platform.system()} {platform.machine()}, CPU",
        "timing": "FastAPI TestClient POST /search, включая чтение SQLite, без прогрева и сети",
        "warmup_ms": round(warmup_ms, 2),
        "summary": {m: metrics([r for r in rows if r["method"] == m]) for m in METHODS},
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Сохранить сводку и позиции по каждому запросу в JSON")
    args = parser.parse_args()
    result = evaluate()
    print(f"Вариант {result['variant']}. Прогрев индексов {result['warmup_ms']:.0f} мс")
    print("Метод       N   Hit@1   Hit@5   MRR@5   Среднее, мс   Медиана, мс")
    for method, m in result["summary"].items():
        print(f"{method:9} {m['n']:3}  {m['hit@1']:6.1%}  {m['hit@5']:6.1%}"
              f"   {m['mrr@5']:.3f}   {m['mean_ms']:10.2f}   {m['median_ms']:11.2f}")
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
