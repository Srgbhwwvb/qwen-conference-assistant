"""Автономные проверки поиска. Для векторных тестов нужны локальные файлы E5."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app
import search_e5
import storage
import venue
from contracts import SearchQuery
from evaluate_search import METHODS, metrics
from retrieval import BM25, Hit, best_per_source, fuse, retrieve, terms


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DATABASE", tmp_path / "test.db")
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    with TestClient(app.app) as client:
        client.headers["Authorization"] = "Bearer demo-ira"
        yield client


def test_lexical_normalization():
    assert terms("КЛЮЧЕЙ, объёмов! BM25") == terms("ключ объем bm25")
    assert terms("бейджами памятью") == terms("бейдж память")
    assert terms("Где и как?") == []
    assert BM25([("r", "текст")]).search("zzz") == []
    assert BM25([("r", "и")]).search("текст") == []


def test_bm25_weight():
    # Две строки по три слова. В первой частота 2, во второй 0.
    index = BM25([("a", "cat cat dog"), ("b", "dog dog dog")])
    hit, = index.search("cat")
    assert hit.source == "a"
    assert hit.score == pytest.approx(math.log(2) * 2 * 2.2 / (2 + 1.2))


def test_rank_fusion_and_deduplication():
    a, b, c = Hit("a", "A", 500), Hit("b", "B", 2), Hit("c", "C", 0.8)
    lexical = best_per_source([a, b, Hit("a", "другой фрагмент", 10)])
    assert lexical == [a, b]
    fused = fuse(lexical, [c, Hit("b", "B", 0.7)])
    assert fused[0].source == "b"
    assert fused[0].score == pytest.approx(2 / 12)
    assert [h.source for h in fuse([], [c, b])] == ["c", "b"]


def test_pool_ignores_padding_and_normalizes():
    hidden = np.array([[[6, 0], [0, 8], [900, 900]]], dtype=np.float32)
    result = search_e5.pool(hidden, np.array([[1, 1, 0]]))
    np.testing.assert_allclose(result, [[0.6, 0.8]], atol=1e-6)


def test_limit_and_last_paragraph():
    encoder = search_e5._encoder(search_e5._revision())
    # Один абзац длиннее 512 токенов, затем уникальный факт в самом конце.
    long_text = "Координаты маршрута " * 400 + "финиш"
    pieces = list(encoder.split(long_text, "passage: "))
    assert len(pieces) > 1 and all(len(ids) <= 512 for _, ids in pieces)
    assert " ".join(text for text, _ in pieces).split() == long_text.split()
    talks = {"a": {"title": "Путешествие", "thesis": long_text + "\n\nЛедокол достиг Шпицбергена."}}
    for method in METHODS:
        q = SearchQuery(query="Ледокол достиг Шпицбергена", k=1, method=method)
        hit, = retrieve(q, talks, {"b": "Изучаем правила пунктуации."})
        assert hit.source == "a" and "Шпицбергена" in hit.text


@pytest.mark.parametrize("method", METHODS)
def test_same_ids_changed_content(method):
    query = SearchQuery(query="Космическая станция", method=method)
    a, b = "Космическая станция", "Классическая музыка"
    first = {"x": a, "y": b}
    second = {"x": b, "y": a}
    for data, key in [(first, "x"), (second, "y"), (first, "x")]:
        assert retrieve(query, {}, data)[0].source == key
    assert retrieve(query, {}, {}) == []


def test_api_is_read_only_even_with_pending_booking(api):
    with storage.connect() as db:
        talk = venue.talks(db)["talk-010"]
        pending = venue.propose(db, "u1", "test", talk, "1A")
        assert pending.status == "pending"
    with storage.connect() as db:
        before = list(db.iterdump())

    def request(method):
        body = {"query": "Где получить бейдж?", "method": method, "k": 1}
        response = api.post("/search", json=body)
        assert response.status_code == 200
        assert response.json() == {"ids": ["rule-001"]}

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(request, METHODS))
    with storage.connect() as db:
        assert before == list(db.iterdump())


def test_no_silent_fallback_when_e5_is_missing(api, tmp_path, monkeypatch):
    monkeypatch.setattr(search_e5, "FOLDER", tmp_path)
    for method in METHODS:
        response = api.post("/search", json={"query": "Бейдж", "method": method})
        if method == "lexical":
            assert response.status_code == 200
        else:
            assert response.status_code == 503 and "fetch_encoder.py" in response.text


def test_api_bounds_and_no_label_in_request(api):
    valid = {"query": "Анализ данных", "method": "hybrid", "k": 10}
    ids = api.post("/search", json=valid).json()["ids"]
    assert len(ids) == len(set(ids)) == 10
    for bad in [{"query": " "}, {"method": "bad"}, {"k": 0}, {"k": 11}, {"source": "a"}]:
        assert api.post("/search", json=valid | bad).status_code == 422
    api.headers.pop("Authorization")
    assert api.post("/search", json=valid).status_code == 401


def test_metrics_include_misses():
    rows = [dict(rank=r, ms=i) for i, r in enumerate([1, 2, 5, None], 1)]
    m = metrics(rows)
    assert m["hit@1"] == 0.25 and m["hit@5"] == 0.75
    assert m["mrr@5"] == pytest.approx((1 + 0.5 + 0.2) / 4)
    assert m["mean_ms"] == m["median_ms"] == 2.5
