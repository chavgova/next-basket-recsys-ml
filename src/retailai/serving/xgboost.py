from datetime import datetime
from pathlib import Path

from retailai.artifacts.manifest import read_json
from retailai.config import CandidateSettings, Settings
from retailai.data.pipeline import resolve_run
from retailai.data.supervised import build_prediction_pairs, load_supervised_inputs
from retailai.models.xgboost_model import load_xgboost, predict_products
from retailai.serving.predictor import Predictor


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
    model = load_xgboost(bundle, threads=active.run.polars_threads)
    columns = manifest["feature_columns"]
    top_k = manifest["top_k"]

    if model.n_features_in_ != len(columns):
        raise ValueError("Feature manifest does not match the saved model")

    def classify(customer_id: str, anchor: datetime) -> list[str]:
        if (
            anchor < active.temporal.train_cutoff
        ):  # making sure the model does not predict events it was trained on
            raise ValueError("Checkout predates this model's training cutoff")

        pairs = build_prediction_pairs(inputs, active, customer_id, anchor)
        return predict_products(model, pairs, columns, top_k)

    return run.name, Predictor(inputs.event_index, classify)
