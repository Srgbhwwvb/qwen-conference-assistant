"""Опциональный dense-энкодер BGE-M3 для compare_search.py. Вычисления на CPU."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from fetch_encoder import digest


BASE = "https://huggingface.co/Xenova/bge-m3/resolve/4de13258303883538bd53b696b452bf8099f0858/"
FILES = {
    "tokenizer.json": "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
    "onnx/model_quantized.onnx": "0826f8c1ab9edf1801db86c61919d4d108e8bfc0b809ec823ad366882ff0b77d",
}


def install(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for source, expected in FILES.items():
        target = folder / Path(source).name
        if target.exists():
            if digest(target) != expected:
                raise ValueError(f"Другая версия файла {target}")
            continue
        print("Загрузка BGE-M3", source, flush=True)
        with TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / target.name
            with urlopen(BASE + source, timeout=120) as stream, path.open("wb") as out:
                shutil.copyfileobj(stream, out)
            if digest(path) != expected:
                raise ValueError(f"Не совпала контрольная сумма {source}")
            path.replace(target)


class BGE:
    def __init__(self, folder):
        install(folder)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json")).compile()
        self.pad = self.tokenizer.token_to_id("<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = ort.InferenceSession(str(folder / "model_quantized.onnx"),
                                          sess_options=options, providers=["CPUExecutionProvider"])

    def split(self, text, prefix):
        ids = self.tokenizer.encode(prefix + text).ids
        if len(ids) > 8192:
            raise ValueError("Документ превышает контекст BGE-M3. Сравнение целых текстов невозможно")
        yield text, ids

    def embed(self, rows):
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        vectors = np.empty((len(rows), 1024), dtype=np.float32)
        for start in range(0, len(order), 8):
            batch = order[start:start + 8]
            ids = np.full((len(batch), len(rows[batch[-1]])), self.pad, dtype=np.int64)
            mask = np.zeros_like(ids)
            for i, index in enumerate(batch):
                length = len(rows[index])
                ids[i, :length] = rows[index]
                mask[i, :length] = 1
            hidden = self.model.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
            # В этой версии BGE-M3 dense-представление берётся из первого токена (CLS).
            cls = hidden[:, 0, :]
            vectors[batch] = cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12)
        return vectors
