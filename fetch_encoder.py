"""Install or verify the pinned E5 tokenizer and CPU encoder."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import shutil

BASE = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/"
FILES = {
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "onnx/model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
}


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def install():
    folder = Path(__file__).parent / "encoder"
    folder.mkdir(exist_ok=True)
    for source, expected in FILES.items():
        dest = folder / Path(source).name
        if not dest.exists():
            print("Загрузка", source)
            with TemporaryDirectory(dir=folder) as temp:
                staged = Path(temp) / dest.name
                with urlopen(BASE + source, timeout=90) as response, staged.open('wb') as out:
                    shutil.copyfileobj(response, out)
                if digest(staged) != expected:
                    raise ValueError(f"Контрольная сумма не совпала для {source}")
                staged.replace(dest)
        elif digest(dest) != expected:
            raise ValueError(f"Проверьте версию файла {dest}")
        print("Проверен", dest.name)


def check_cpu():
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    folder = Path(__file__).parent / "encoder"
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json")).compile()
    model = ort.InferenceSession(str(folder / "model_quantized.onnx"),
                                 providers=["CPUExecutionProvider"])
    ids = np.array([tokenizer.encode("query: Где получить бейдж?").ids], dtype=np.int64)
    hidden = model.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids),
                              "token_type_ids": np.zeros_like(ids)})[0]
    if hidden.shape != (*ids.shape, 384) or not np.isfinite(hidden).all():
        raise ValueError(f"Неожиданный результат E5: {hidden.shape}")
    print("E5 работает на CPU. Размерность вектора токена — 384.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Скачать и проверить файлы E5")
    parser.add_argument("--check", action="store_true", help="Выполнить пробный запрос на CPU")
    options = parser.parse_args()
    install()
    if options.check:
        check_cpu()
