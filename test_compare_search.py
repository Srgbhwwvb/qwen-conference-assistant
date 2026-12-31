"""Проверки эксперимента без скачивания энкодеров и без вызовов Qwen."""

import numpy as np
import pytest

import compare_search as experiment
import retrieval


def test_pairs_do_not_bridge_boundaries():
    text = "Граф цитирования. Память агента\nПоиск по теме"
    tokens = experiment.bigram_terms(text)
    assert [t for t in tokens if isinstance(t, str)] == retrieval.terms(text)
    assert [t for t in tokens if isinstance(t, tuple)] == [
        ("граф", "цитирование"), ("память", "агент")
    ]


def test_pairs_disambiguate_order_without_modifying_production():
    docs = [("a", "retrieval dense"), ("b", "dense retrieval")]
    queries = ["dense retrieval"]
    before = experiment.lexical(docs, queries, False)
    paired = experiment.lexical(docs, queries, True)
    assert before[0][0].score == before[0][1].score
    assert paired[0][0].source == "b" and paired[0][0].score > paired[0][1].score
    assert retrieval.terms is experiment.BASE_TERMS
    assert experiment.lexical(docs, queries, False) == before


def test_hit_is_not_recall_for_multiple_relevant_documents():
    hits = [retrieval.Hit("a", "", 0.9), retrieval.Hit("c", "", 0.8)]
    s = experiment.evaluate([("Q", {"a", "b"})], [hits])
    assert s["hit@5"] == 1
    assert s["recall@5"] == 0.5
    assert experiment.evaluate([("Q", {"a"})], [hits])["recall@5"] == 1


def test_best_chunk_and_mean_can_rank_differently():
    keys = ["a", "a", "b"]
    matrix = np.array([[1., 0.], [0., 1.], [0.8, 0.6]])
    query = np.array([1., 0.])
    best = experiment.rank_vectors(keys, matrix, query)
    assert len(best) == 2 and best[0].source == "a"
    ids, means = experiment.centroids(keys, matrix)
    assert np.linalg.norm(means, axis=1) == pytest.approx([1., 1.])
    assert experiment.rank_vectors(ids, means, query)[0].source == "b"


def test_views_keep_title_and_last_fact():
    talks = {"a": dict(title="Термодинамика", speaker="Ира", track="Теория",
                       abstract="Аннотация.", thesis="Первое предложение. Второе.\n\nПоследний факт.")}
    views = experiment.document_views(talks, {"b": "Первое правило. Оговорка."})
    for chunks in views.values():
        assert {k for k, _ in chunks} == {"a", "b"}
        assert any("Последний факт." in s and "Термодинамика" in s for k, s in chunks if k == "a")
    assert len(views["whole"]) == 2
