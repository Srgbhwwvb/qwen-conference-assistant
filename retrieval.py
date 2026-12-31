"""Поиск в открытых материалах конференции. Не обращается к Qwen или к БД."""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

from pymorphy3 import MorphAnalyzer

import search_e5
from contracts import SearchQuery


@dataclass(frozen=True)
class Hit:
    source: str
    text: str
    score: float


def rule_sentences(rules):
    """Одно правило может охватывать несколько независимых тем."""
    for key, text in sorted(rules.items()):
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        if len(parts) > 1:
            for sentence in parts:
                yield key, sentence


def passages(talks, rules):
    """Группируем соседние абзацы. Точный предел в токенах проверяет E5."""
    for source, body in sorted(rules.items()):
        if body.strip():
            yield source, body.strip()
    for source, row in sorted(talks.items()):
        talk = dict(row)  # venue.talks возвращает sqlite3.Row
        title = talk.get("title", "")
        intro = ". ".join(talk[key] for key in ("speaker", "track", "abstract") if talk.get(key))
        parts = [intro, *talk.get("thesis", "").split("\n\n")]
        block = title
        for part in filter(None, map(str.strip, parts)):
            if block != title and len(block) + len(part) > 600:
                yield source, block
                block = title
            block = (block + "\n" + part).strip()
        if block:
            yield source, block


STOP = frozenset(
    "а без в во где для до его за и из или как какой какая какие какого к когда ли "
    "мне можно на о об от по при с со сколько у что это я".split()
)


@lru_cache(maxsize=1)
def _morphology():
    return MorphAnalyzer(lang="ru")


@lru_cache(maxsize=8192)
def _lemma(word):
    # Латинские термины и числа оставляем как есть.
    if not re.fullmatch("[а-я]{1,64}", word):
        return word
    return _morphology().normal_forms(word)[0].replace("ё", "е")


def terms(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    words = re.findall(r"[^\W_]+", text)
    return [_lemma(w) for w in words if w not in STOP]


def best_per_source(hits):
    """Разные фрагменты одного доклада не должны заполнять всю выдачу."""
    best = {}
    for hit in hits:
        prev = best.get(hit.source)
        if prev is None or hit.score > prev.score:
            best[hit.source] = hit
    return sorted(best.values(), key=lambda h: (-h.score, h.source))


class BM25:
    def __init__(self, chunks, k1=1.2, b=0.75, *, tokenize=None):
        self.chunks = chunks
        self.tokenize = tokenize or terms
        counts = [Counter(self.tokenize(text)) for _, text in chunks]
        n = len(counts)
        mean = sum(c.total() for c in counts) / n if n else 0
        df = Counter(term for c in counts for term in c)
        self.postings = defaultdict(list)
        for i, count in enumerate(counts):
            if not count:
                continue
            norm = k1 * (1 - b + b * count.total() / mean)
            for word, tf in count.items():
                idf = math.log1p((n - df[word] + 0.5) / (df[word] + 0.5))
                weight = idf * tf * (k1 + 1) / (tf + norm)
                self.postings[word].append((i, weight))

    def search(self, query):
        scores = defaultdict(float)
        for word in dict.fromkeys(self.tokenize(query)):
            for i, weight in self.postings.get(word, ()):
                scores[i] += weight
        return best_per_source(Hit(*self.chunks[i], score) for i, score in scores.items())


def fuse(lexical, vector, constant=10, depth=20):
    """Reciprocal Rank Fusion по документам. Отсутствие в списке даёт 0."""
    scores = defaultdict(float)
    snippets = {}
    # При равенстве сумм приоритет у более высокого векторного результата.
    for ranking in (vector, lexical):
        for rank, hit in enumerate(ranking[:depth], 1):
            scores[hit.source] += 1 / (constant + rank)
            if hit.source not in snippets or rank < snippets[hit.source][0]:
                snippets[hit.source] = (rank, hit.text)
    order = sorted(scores, key=scores.get, reverse=True)
    return [Hit(key, snippets[key][1], scores[key]) for key in order]


# Ключ — сами открытые тексты и идентификаторы. Даже если id на двух
# наборах совпадают, изменение содержания приведёт к перестроению индекса.
_bm25 = lru_cache(maxsize=2)(BM25)
_lexical_lock = Lock()


def retrieve(request: SearchQuery, talks, rules, *, eligible=None) -> list[Hit]:
    """Общий вход для /search и инструмента агента. Возвращает также фрагменты."""
    chunks = tuple(passages(talks, rules))
    if not chunks or eligible == set() or not any(c.isalnum() for c in request.query):
        return []
    lexical = []
    if request.method in ("lexical", "hybrid"):
        with _lexical_lock:
            index = _bm25(chunks)
        lexical = index.search(request.query)
        if eligible is not None:
            lexical = [h for h in lexical if h.source in eligible]
        if request.method == "lexical":
            return lexical[:request.k]

    # В E5 индексируем и правило целиком, и его отдельные предложения.
    # Для ответа сохраняем контекст правила, включая оговорки и исключения.
    sentences = tuple(rule_sentences(rules))
    vector = best_per_source(
        Hit(key, rules.get(key, text), score)
        for key, text, score in search_e5.search(chunks + sentences, request.query)
        if eligible is None or key in eligible
    )
    if request.method == "vector":
        return vector[:request.k]
    return fuse(lexical, vector)[:request.k]
