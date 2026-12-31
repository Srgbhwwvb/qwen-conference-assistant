"""Локальный multilingual-e5-small. Веса скачиваются только через fetch_encoder.py."""

from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

import fetch_encoder


FOLDER = Path(__file__).with_name("encoder")
LIMIT = 512
_build_lock = Lock()


class EncoderUnavailable(RuntimeError):
    pass


def _revision():
    try:
        stats = [(FOLDER / Path(name).name).stat() for name in fetch_encoder.FILES]
    except FileNotFoundError as error:
        raise EncoderUnavailable("Установите E5 командой python fetch_encoder.py --check") from error
    return tuple((s.st_ino, s.st_size, s.st_mtime_ns) for s in stats)


def pool(hidden, mask):
    """Среднее по настоящим токенам, затем нормировка каждого вектора."""
    masked = hidden * mask[:, :, None].astype(np.float32)
    means = masked.sum(axis=1) / mask.sum(axis=1, keepdims=True, dtype=np.float32)
    return means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)


class Encoder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        for name, digest in fetch_encoder.FILES.items():
            path = FOLDER / Path(name).name
            if fetch_encoder.digest(path) != digest:
                raise EncoderUnavailable(f"Проверьте версию файла {path.name} в encoder/")
        self.tokenizer = Tokenizer.from_file(str(FOLDER / "tokenizer.json")).compile()
        self.pad = self.tokenizer.token_to_id("<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = ort.InferenceSession(
            str(FOLDER / "model_quantized.onnx"), sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def split(self, text, prefix):
        """Проверяем длину с префиксом и служебными токенами, не отрезаем хвост."""
        ids = self.tokenizer.encode(prefix + text).ids
        if len(ids) <= LIMIT:
            yield text, ids
            return
        mid = len(text) // 2
        cut = text.rfind(" ", mid // 2, mid + 1)
        if cut <= 0:
            cut = mid
        yield from self.split(text[:cut], prefix)
        yield from self.split(text[cut:].lstrip(), prefix)

    def embed(self, rows):
        """Соседние по длине строки дополняем до максимума внутри мини-батча."""
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        vectors = np.empty((len(rows), 384), dtype=np.float32)
        for start in range(0, len(order), 8):
            batch = order[start:start + 8]
            ids = np.full((len(batch), len(rows[batch[-1]])), self.pad, dtype=np.int64)
            mask = np.zeros_like(ids)
            for i, index in enumerate(batch):
                length = len(rows[index])
                ids[i, :length] = rows[index]
                mask[i, :length] = 1
            hidden = self.model.run(None, {
                "input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)
            })[0]
            vectors[batch] = pool(hidden, mask)
        return vectors


@lru_cache(maxsize=1)
def _encoder(revision):
    return Encoder()


@lru_cache(maxsize=2)
def _index(chunks, encoder):
    passages, rows = [], []
    for source, text in chunks:
        for piece, ids in encoder.split(text, "passage: "):
            passages.append((source, piece))
            rows.append(ids)
    return passages, encoder.embed(rows)


def search(chunks, query):
    # Только загрузка и построение индекса требуют блокировки при первом запросе.
    with _build_lock:
        encoder = _encoder(_revision())
        passages, matrix = _index(chunks, encoder)
    rows = [ids for _, ids in encoder.split(query, "query: ")]
    vector = encoder.embed(rows).mean(axis=0)
    vector /= max(np.linalg.norm(vector), 1e-12)
    scores = matrix @ vector  # Скалярное произведение единичных векторов = косинус.
    return [(source, text, float(score)) for (source, text), score in zip(passages, scores)]
