from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numpy.typing import NDArray
from xgboost import XGBClassifier

from retailai.artifacts.manifest import read_json, write_json
from retailai.config import Settings
from retailai.data.pipeline import resolve_run


def feature_matrix(rows: pl.DataFrame, columns: list[str]) -> NDArray[np.float32]:
    return rows.select(pl.col(columns).cast(pl.Float32)).to_numpy()


def train_xgboost(settings: Settings, run_id: str) -> Path:
    run = resolve_run(settings, run_id)
    train_dir = settings.paths.artifact_dir / run.name / "supervised" / "train"
    export = read_json(train_dir / "manifest.json")

    if export["dataset_run_id"] != run.name or export["split"] != "train":
        raise ValueError("Expected the training export for this dataset run")

    columns = [field["name"] for field in export["feature_schema"]]
    config = settings.xgboost

    params = {
        "n_estimators": config.n_estimators,
        "max_depth": config.max_depth,
        "learning_rate": config.learning_rate,
        "objective": "binary:logistic",
        "tree_method": "hist",
        "random_state": settings.run.seed,
        "n_jobs": settings.run.polars_threads,
    }
    manifest = {
        "dataset_run_id": run.name,
        "feature_columns": columns,
        "candidate_settings": export["candidate_settings"],
        "top_k": config.top_k,
        "params": params,
    }
    output = settings.paths.artifact_dir / run.name / "models" / "xgboost"

    if output.exists():
        if (output / "model.json").is_file() and read_json(output / "manifest.json") == manifest:
            return output
        raise FileExistsError(f"Different or incomplete model bundle at {output}")

    rows = (
        pl.scan_parquet(str(train_dir / "pairs" / "*.parquet"))
        .select(pl.col(columns).cast(pl.Float32), "label")
        .collect()
    )

    model = XGBClassifier(**params)
    model.fit(feature_matrix(rows, columns), rows["label"].to_numpy())
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output.parent, prefix=".pending-") as directory:
        staging = Path(directory)
        model.save_model(staging / "model.json")
        write_json(staging / "manifest.json", manifest)
        staging.rename(output)

    return output


def load_xgboost(bundle: Path, *, threads: int) -> XGBClassifier:
    model = XGBClassifier(n_jobs=threads)
    model.load_model(bundle / "model.json")
    return model


def score_candidates(model: XGBClassifier, pairs: pl.DataFrame, columns: list[str]) -> pl.Series:
    return pl.Series("score", model.predict_proba(feature_matrix(pairs, columns))[:, 1])


def predict_products(
    model: XGBClassifier,
    pairs: pl.DataFrame,
    columns: list[str],
    top_k: int,
) -> list[str]:
    if pairs.is_empty():
        return []

    return (
        pairs.select("product_id")
        .with_columns(score_candidates(model, pairs, columns))
        .sort(["score", "product_id"], descending=[True, False])
        .head(top_k)["product_id"]
        .to_list()
    )
