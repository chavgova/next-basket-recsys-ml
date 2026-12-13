from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from retailai.artifacts.manifest import read_json
from retailai.config import CandidateSettings, Settings
from retailai.data.pipeline import resolve_run
from retailai.data.supervised import build_prediction_pairs, load_supervised_inputs
from retailai.models.xgboost_model import load_xgboost
from retailai.models.xgboost_model import score_candidates as score_xgboost
from retailai.serving.predictor import Predictor


def load_candidate_scorer(
    bundle: Path, manifest: dict[str, Any], *, threads: int
) -> Callable[[pl.DataFrame], pl.Series]:
    # Default for XGBoost without an explicit model type
    model_type = manifest.get("model_type", "XGBoost")
    
    if model_type == "XGBoost":
        model = load_xgboost(bundle, threads=threads)
        columns = manifest["feature_columns"]
        if model.n_features_in_ != len(columns):
            raise ValueError("Feature manifest does not match the saved model")
        return lambda pairs: score_xgboost(model, pairs, columns)

    if model_type == "TwoTowerNN":
        # PyTorch import only for two-tower bundles
        from retailai.models.two_tower_nn import load_two_tower, score_two_tower

        tower_model = load_two_tower(bundle, manifest, threads=threads)
        return lambda pairs: score_two_tower(tower_model, pairs, manifest)

    raise ValueError(f"Unsupported model type: {model_type}")


def load_model_predictor(
    settings: Settings,
    bundle: Path,
    *,
    expected_run_id: str | None = None,
) -> tuple[str, Predictor]:
    manifest = read_json(bundle / "manifest.json")
    run = resolve_run(settings, manifest["dataset_run_id"])
    if expected_run_id is not None and run.name != expected_run_id:
        raise ValueError("Requested dataset run does not match the model bundle")

    active = settings.model_copy(
        update={"candidates": CandidateSettings.model_validate(manifest["candidate_settings"])}
    )
    cluster_file = read_json(run / "manifest.json").get("feature_clusters")
    inputs = load_supervised_inputs(run, active, None, None, cluster_file)
    score_candidates = load_candidate_scorer(bundle, manifest, threads=active.run.polars_threads)
    top_k = manifest["top_k"]

    def classify(customer_id: str, anchor: datetime) -> list[str]:
        if anchor < active.temporal.train_cutoff:
            raise ValueError("Checkout predates this model's training cutoff")

        pairs = build_prediction_pairs(inputs, active, customer_id, anchor)
        if pairs.is_empty():
            return []
        scored = pairs.select("product_id").with_columns(score_candidates(pairs))
        ordered = scored.sort(["score", "product_id"], descending=[True, False])
        return ordered["product_id"].head(top_k).to_list()

    return run.name, Predictor(inputs.event_index, classify)
