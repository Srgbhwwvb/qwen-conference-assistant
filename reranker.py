"""Опциональный cross-encoder. Проверяем локальные веса, загружаем только из CLI."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer
import onnxruntime as ort

from fetch_encoder import digest
from retrieval import Hit

BASE = "https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/resolve/1427fd652930e4ba29e8149678df786c240d8825/"
FILES = {
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    "onnx/model_qint8_arm64.onnx": "1825907d6c1a9001ff78124780bbde20a614a8c3df3b63409cf3c72c6fe5c8b4",
}
FOLDER = Path(__file__).parent / "encoder/mmarco"


def check(download=False):
    if download:
        FOLDER.mkdir(exist_ok=True, parents=True)
    for name, sha in FILES.items():
        dest = FOLDER / Path(name).name
        if not dest.exists() and download:
            with TemporaryDirectory(dir=FOLDER) as td:
                tmp = Path(td) / dest.name
                print("Загрузка", name, flush=True)
                with urlopen(BASE + name, timeout=120) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if digest(tmp) != sha:
                    raise ValueError(f"Контрольная сумма {name} не совпала")
                tmp.replace(dest)
        if not dest.exists() or digest(dest) != sha:
            raise ValueError("Проверьте веса с помощью python reranker.py")


class Reranker:
    def __init__(self):
        check()
        self.tok = Tokenizer.from_file(str(FOLDER / "tokenizer.json")).compile()
        self.pad = self.tok.token_to_id("<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = ort.InferenceSession(str(FOLDER / "model_qint8_arm64.onnx"),
                                          sess_options=options, providers=["CPUExecutionProvider"])

    def __call__(self, query, hits):
        if not hits:
            return []
        rows = [self.tok.encode((query, h.text)).ids for h in hits]
        # У XLM-R последним идёт </s>. Сохраняем его при ограничении длины.
        rows = [row if len(row) <= 512 else row[:511] + row[-1:] for row in rows]
        ids = np.full((len(rows), max(map(len, rows))), self.pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = row
            mask[i, :len(row)] = 1
        scores = self.model.run(["logits"], dict(input_ids=ids, attention_mask=mask))[0].ravel()
        if not np.all(np.isfinite(scores)):
            raise ValueError("Некорректные оценки реранкера")
        scored = [Hit(h.source, h.text, float(s)) for h, s in zip(hits, scores, strict=True)]
        return sorted(scored, key=lambda h: -h.score)


if __name__ == "__main__":
    check(download=True)

