from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np

from retailai.artifacts.manifest import atomic_output, sha256
from retailai.features.clustering import Matrix

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILE = "onnx/model_quint8_avx2.onnx"
FILES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    MODEL_FILE: "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
}
DIMENSIONS = 384
MAX_TOKENS = 128
ENCODER_CONFIG = {
    "model": MODEL_ID,
    "revision": REVISION,
    "onnx_export": MODEL_FILE,
    "files_sha256": FILES,
    "max_tokens": MAX_TOKENS,
    "pooling": "attention_masked_mean",
    "normalization": "l2",
    "text_preprocessing": "lowercase_and_collapse_whitespace",
    "dimensions": DIMENSIONS,
}


def cached_file(cache_dir: Path, filename: str, *, offline: bool) -> Path:
    checksum = FILES[filename]
    path = cache_dir / REVISION / Path(filename).name
    if path.is_file() and sha256(path) == checksum:
        return path
    if offline:
        raise FileNotFoundError(
            f"Cached MiniLM file missing or invalid at {path}. Run prepare with network access first."
        )
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{filename}"
    with atomic_output(path) as temporary:
        with urlopen(url, timeout=90) as response, temporary.open("wb") as target:
            copyfileobj(response, target)
        if sha256(temporary) != checksum:
            raise ValueError(f"MiniLM checksum mismatch for {filename}")
    return path


class MiniLM:
    def __init__(self, cache_dir: Path, *, offline: bool, threads: int = 4) -> None:
        import onnxruntime as ort  # type: ignore[import-untyped]
        from tokenizers import Tokenizer  # type: ignore[import-untyped]

        self.tokenizer = Tokenizer.from_file(str(cached_file(cache_dir, "tokenizer.json", offline=offline)))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(cached_file(cache_dir, MODEL_FILE, offline=offline)),
            options,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = [item.name for item in self.session.get_inputs()]
        self.vectors: dict[str, Matrix] = {}

    def __call__(self, descriptions: list[str]) -> Matrix:
        missing = list(dict.fromkeys(title for title in descriptions if title not in self.vectors))
        for start in range(0, len(missing), 64):
            batch = missing[start : start + 64]
            tokens = self.tokenizer.encode_batch(batch)
            arrays = {
                "input_ids": np.asarray([row.ids for row in tokens], dtype=np.int64),
                "attention_mask": np.asarray([row.attention_mask for row in tokens], dtype=np.int64),
                "token_type_ids": np.asarray([row.type_ids for row in tokens], dtype=np.int64),
            }
            token_vectors = self.session.run(None, {name: arrays[name] for name in self.inputs})[0]
            mask = arrays["attention_mask"].astype(np.float32)[..., None]
            pooled = (token_vectors * mask).sum(axis=1) / mask.sum(axis=1)
            embeddings = (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype(np.float64)
            self.vectors.update(zip(batch, embeddings, strict=True))
        return np.asarray([self.vectors[title] for title in descriptions], dtype=np.float64).reshape(
            -1, DIMENSIONS
        )
