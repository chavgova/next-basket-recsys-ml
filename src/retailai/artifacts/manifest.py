import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import polars as pl

ARTIFACT_SCHEMA_VERSION = 1


def sha256(path: Path) -> str:
    with path.open("rb") as source_file:
        return hashlib.file_digest(source_file, "sha256").hexdigest()


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        yield temporary_path
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_json(path: Path, payload: object) -> None:
    with atomic_output(path) as temporary_path:
        temporary_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n"
        )


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def write_parquet(path: Path, frame: pl.DataFrame) -> None:
    with atomic_output(path) as temporary_path:
        frame.write_parquet(temporary_path, compression="zstd")
