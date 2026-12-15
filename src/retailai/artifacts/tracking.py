import json
import os
from pathlib import Path
from time import time

from retailai.artifacts.manifest import read_json, sha256

EXPERIMENT_NAME = "RetailAI next basket"


def track_model(bundle: Path, report: Path | None = None) -> None:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        return

    # keeping CLI stdout reserved for the path Airflow reads
    os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    from mlflow import MlflowClient, set_experiment, set_tracking_uri
    from mlflow.entities import Metric

    set_tracking_uri(uri)
    experiment = set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(uri)
    manifest_path = bundle / "manifest.json"
    manifest = read_json(manifest_path)
    model_type = manifest.get("model_type", "XGBoost")
    dataset_run_id = manifest["dataset_run_id"]

    # matching the saved bundle across separate train and evaluate commands
    bundle_hash = sha256(manifest_path)
    runs = client.search_runs([experiment.experiment_id], f"tags.bundle_manifest_sha256 = '{bundle_hash}'")
    run = (
        runs[0]
        if runs
        else client.create_run(
            experiment.experiment_id,
            run_name=f"{model_type} · {dataset_run_id[:8]}",
            tags={
                "model_type": model_type,
                "dataset_run_id": dataset_run_id,
                "bundle_manifest_sha256": bundle_hash,
            },
        )
    )
    run_id = run.info.run_id
    timestamp = int(time() * 1000)
    if run.info.status != "FINISHED":
        params = {
            "top_k": manifest["top_k"],
            "features": len(manifest["feature_columns"]),
            **manifest["params"],
            **{f"candidates.{name}": value for name, value in manifest["candidate_settings"].items()},
        }
        if model_type == "TwoTowerNN":
            params.update({name: manifest[name] for name in ("best_epoch", "seed", "loss") if name in manifest})
        for name, value in params.items():
            client.log_param(run_id, name, value)

        client.log_artifact(run_id, str(manifest_path), "model")

        if model_type == "TwoTowerNN":
            client.log_artifact(run_id, str(bundle / "model.pt"), "model")
            curves = bundle / "training_curves.png"

            if curves.is_file():
                client.log_artifact(run_id, str(curves), "model")
            history_path = bundle / "training_history.json"

            if history_path.is_file():
                client.log_artifact(run_id, str(history_path), "model")
            history = json.loads(history_path.read_text()) if history_path.is_file() else []

            for epoch in history:
                step = epoch["epoch"]
                client.log_batch(
                    run_id,
                    metrics=[
                        Metric(f"epoch.{name}", value, timestamp, step)
                        for name, value in epoch.items()
                        if name != "epoch"
                    ],
                )
        else:
            client.log_artifact(run_id, str(bundle / "model.json"), "model")
        client.set_terminated(run_id)

    if report is not None:
        result = read_json(report)
        split = result["split"]
        values = {
            f"{split}.checkouts": result["checkouts"],
            **{f"{split}.{name}": value for name, value in result["metrics"].items()},
            **{f"{split}.candidates.{name}": value for name, value in result["candidate_generation"].items()},
        }

        client.log_artifact(run_id, str(report), "evaluation")
        client.log_batch(
            run_id,
            metrics=[
                Metric(name, value, timestamp, 0)
                for name, value in values.items()
                if run.data.metrics.get(name) != value
            ],
        )
