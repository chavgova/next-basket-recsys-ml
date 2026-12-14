import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import polars as pl
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient
from polars.testing import assert_frame_equal

from retailai.api.app import app, create_app
from retailai.artifacts.manifest import read_json
from retailai.artifacts.tracking import EXPERIMENT_NAME
from retailai.cli import main
from retailai.config import Settings
from retailai.contracts import Split
from retailai.data.pipeline import resolve_run
from retailai.data.supervised import (
    build_prediction_pairs,
    export_supervised_preprocessed_data,
    load_supervised_inputs,
)

BATCH_FIXTURE = Path(__file__).parents[1] / "fixtures" / "batch_requests.csv"


def test_workbook_to_prepared_run_and_serving(
    settings: Settings,
    fixture_workbook: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert fixture_workbook == settings.paths.workbook
    config = tmp_path / "configs" / "base.yaml"
    config.parent.mkdir()
    config.write_text(settings.model_dump_json())
    arguments = ["--config", str(config)]

    assert main([*arguments, "ingest"]) == 0
    ingest_manifest = read_json(settings.paths.dataset_dir / "ingestion" / "ingestion.json")
    assert ingest_manifest["raw_rows"] == 11
    assert len(ingest_manifest["workbook_sha256"]) == 64
    capsys.readouterr()
    assert main([*arguments, "prepare", "--offline"]) == 0
    run_id = capsys.readouterr().out.strip()
    run_path = settings.paths.dataset_dir / "runs" / run_id
    assert read_json(run_path / "manifest.json")["feature_reference_end_exclusive"] == "2011-03-01T00:00:00"
    assert read_json(run_path / "cleaning.json")["cleaned_rows"] == 10
    assert pl.read_parquet(run_path / "contexts.parquet").height == 6
    assert pl.read_parquet(run_path / "customer_anchor_features.parquet").height == 3

    batch_output = tmp_path / "batch.parquet"
    batch_args = [*arguments, "predict-batch", str(BATCH_FIXTURE), str(batch_output), "--run-id", run_id]
    with pytest.raises(SystemExit, match="1"):
        main(batch_args)
    assert "No classifier is configured" in capsys.readouterr().err
    assert not batch_output.exists()

    anchor = datetime(2011, 8, 1)
    classify = Mock()
    classify.return_value = ["10003", "10001", "10003"]
    assert main(batch_args, classify=classify) == 0
    batch_prediction = pl.read_parquet(batch_output).row(0, named=True)
    with TestClient(create_app(settings, classify=classify)) as client:
        assert client.get("/ready").json() == {"status": "ready", "dataset_run_id": run_id}
        response = client.post("/predict", json={"customer_id": "00001", "anchor_timestamp": anchor.isoformat()})
        assert response.status_code == 200
        assert set(response.json()["product_ids"]) == set(batch_prediction["product_ids"]) == {"10001", "10003"}
        classify.assert_called_with("00001", anchor)
        assert client.post("/predict", json={"customer_id": "missing"}).status_code == 422
        assert (
            client.post("/predict", json={"customer_id": "00001", "anchor_timestamp": "2011-08-02"}).status_code
            == 422
        )
        assert client.post("/predict", json={"customer_id": " "}).status_code == 422
        classify.return_value = []
        assert client.post("/predict", json={"customer_id": "00001"}).json()["product_ids"] == []
        classify.assert_called_with("00001", datetime(2011, 10, 4))


def test_api_reports_unavailable_classifier(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json={"customer_id": "missing"}).status_code == 503


@pytest.fixture
def prepared_run(
    settings: Settings,
    write_workbook: Callable[[Path, list[list[tuple[object, ...]]]], Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> tuple[list[str], str]:
    def sale(invoice: str, day: str, sku: str, customer: str = "007") -> tuple[object, ...]:
        return invoice, sku, sku, 1, datetime.fromisoformat(day), 2, customer, "UK"

    write_workbook(
        settings.paths.workbook,
        [
            [
                sale("book1", "2010-12-01T10:00:00", "10001"),
                sale("book1", "2010-12-01T10:00:00", "10002"),
                sale("book2", "2010-12-02T10:00:00", "10001"),
                sale("somethingelse", "2010-12-02T11:00:00", "10003", "002"),
                sale("book3", "2010-12-02T12:00:00", "10001"),
                sale("book4", "2011-01-03T10:00:00", "10001"),
            ],
            [
                sale("book5", "2011-08-01T10:00:00", "10001"),
                sale("book6", "2011-08-03T10:00:00", "10001"),
                sale("book6", "2011-08-03T10:00:00", "10004"),
                sale("book7", "2011-08-04T10:00:00", "10005"),
                sale("book8", "2011-10-01T10:00:00", "10001"),
                sale("book9", "2011-10-02T10:00:00", "10001"),
            ],
        ],
    )
    config = tmp_path / "configs" / "base.yaml"
    config.parent.mkdir()
    config.write_text(settings.model_dump_json())
    args = ["--config", str(config)]
    assert main([*args, "prepare", "--offline"]) == 0
    return args, capsys.readouterr().out.strip()


def test_monthly_exports_keep_daily_features_and_full_validation_targets(
    settings: Settings,
    prepared_run: tuple[list[str], str],
) -> None:
    args, run_id = prepared_run
    for split in (Split.TRAIN, Split.VALIDATION, Split.TEST):
        assert main([*args, "export-supervised", split.value, "--run-id", run_id]) == 0

    root = settings.paths.artifact_dir / run_id / "supervised"
    train, validation = root / "train", root / "validation"
    assert sorted(path.name for path in (train / "pairs").iterdir()) == ["2010-12.parquet"]
    train_df = pl.read_parquet(train / "pairs" / "2010-12.parquet")
    product_df = train_df.filter(pl.col("product_id") == "10001").sort("anchor_timestamp")
    assert product_df["product_event_count"].to_list() == [None, 1, 1]
    assert product_df["customer_product_event_count"].to_list() == [1, 2, 3]
    assert train_df.filter(pl.col("product_id") == "10003")["product_event_count"].to_list() == [None]
    assert (
        train_df.select(pl.struct("customer_id", "anchor_timestamp", "product_id").n_unique()).item()
        == train_df.height
    )

    targets_df = pl.read_parquet(validation / "contexts.parquet")
    assert targets_df["target_product_ids"].to_list() == [["10001", "10004"], ["10005"]]
    report = read_json(validation / "manifest.json")
    assert report["retrieval"]["target_items"] == 3
    assert report["retrieval"]["retrieved_target_items"] == 1
    assert report["retrieval"]["contexts_without_hits"] == 1
    assert report["feature_schema"] == read_json(train / "manifest.json")["feature_schema"]
    assert pl.read_parquet(root / "test" / "contexts.parquet").height == 1

    assert export_supervised_preprocessed_data(settings, Split.TRAIN, run_id=run_id) == train
    with pytest.raises(FileExistsError, match="different settings"):
        export_supervised_preprocessed_data(settings, Split.TRAIN, run_id=run_id, negatives_per_positive=1)


@pytest.mark.parametrize(
    ("model_type", "model_directory", "weights"),
    [("XGBoost", "xgboost", "model.json"), ("TwoTowerNN", "two_tower_nn", "model.pt")],
)
def test_model_train_reload_and_predict(
    settings: Settings,
    prepared_run,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_type: str,
    model_directory: str,
    weights: str,
) -> None:

    args, run_id = prepared_run
    tracking_uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    tracking = MlflowClient(tracking_uri)
    experiment_id = tracking.create_experiment(EXPERIMENT_NAME, (tmp_path / "mlflow-artifacts").as_uri())

    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)

    override = tmp_path / "model.yaml"
    override.write_text(f"model_type: {model_type}\ntwotowernn:\n  epochs: 2\n  batch_size: 2\n")
    args = [*args, "--override", str(override)]

    for split in ("train", "validation"):
        assert main([*args, "export-supervised", split, "--run-id", run_id]) == 0

    train_args = [*args, "train", "--run-id", run_id]
    assert main(train_args) == 0
    run_artifacts = settings.paths.artifact_dir / run_id
    bundle = run_artifacts / "models" / model_directory
    assert (bundle / weights).is_file()
    assert main(train_args) == 0

    assert main([*args, "evaluate", "--model-dir", str(bundle)]) == 0
    report = read_json(bundle / "evaluation_validation.json")
    manifest = read_json(bundle / "manifest.json")
    export = read_json(run_artifacts / "supervised" / "train" / "manifest.json")
    assert sorted(manifest["feature_columns"]) == sorted(field["name"] for field in export["feature_schema"])
    top_k = manifest["top_k"]
    assert report["model_type"] == model_type
    assert report["top_k"] == top_k
    assert top_k == (settings.twotowernn.top_k if model_type == "TwoTowerNN" else settings.xgboost.top_k)

    if model_type == "TwoTowerNN":
        assert manifest["feature_columns"] == manifest["user_columns"] + manifest["product_columns"]
        assert {"purchased_before", "customer_product_recency_days", "product_in_last_event"} <= set(
            manifest["product_columns"]
        )
        assert (bundle / "training_curves.png").read_bytes().startswith(b"\x89PNG")
        history = json.loads((bundle / "training_history.json").read_text())
        assert len(history) == 2
        assert history[1]["learning_rate"] < history[0]["learning_rate"]
        assert all(0 <= epoch["validation_accuracy"] <= 1 for epoch in history)
        assert all(0 <= epoch["validation_balanced_accuracy"] <= 1 for epoch in history)
        assert "validation_positive_recall" in history[-1]
        best = max(history, key=lambda epoch: epoch["validation_recall_at_k"])
        assert manifest["best_epoch"] == best["epoch"]
        assert report["metrics"]["recall_at_k"] == pytest.approx(best["validation_recall_at_k"])

    assert report["checkouts"] == 2
    assert report["metrics"]["precision_at_k"] == pytest.approx(0.5 / top_k)
    assert report["metrics"]["recall_at_k"] == 0.25
    assert report["metrics"]["hit_rate_at_k"] == 0.5
    assert report["metrics"]["exact_match_at_k"] == 0.0
    assert 0 < report["metrics"]["jaccard_at_k"] < 0.5
    assert report["candidate_generation"]["target_recall"] == pytest.approx(1 / 3)
    assert main([*args, "evaluate", "--model-dir", str(bundle)]) == 0
    assert not (bundle / "evaluation_test.json").exists()
    assert main([*args, "export-supervised", "test", "--run-id", run_id]) == 0
    assert main([*args, "evaluate", "--model-dir", str(bundle), "--split", "test"]) == 0
    assert read_json(bundle / "evaluation_test.json")["checkouts"] == 1

    [tracked_run] = tracking.search_runs([experiment_id])
    tracking_run_id = tracked_run.info.run_id

    assert tracked_run.info.status == "FINISHED"
    assert tracked_run.data.tags["dataset_run_id"] == run_id
    assert tracked_run.data.tags["model_type"] == model_type
    assert tracked_run.data.params["top_k"] == str(top_k)
    assert tracked_run.data.metrics["validation.recall_at_k"] == report["metrics"]["recall_at_k"]
    assert len(tracking.get_metric_history(tracking_run_id, "validation.recall_at_k")) == 1
    assert tracked_run.data.metrics["test.checkouts"] == 1
    assert f"model/{weights}" in {file.path for file in tracking.list_artifacts(tracking_run_id, "model")}
    assert {file.path for file in tracking.list_artifacts(tracking_run_id, "evaluation")} == {
        "evaluation/evaluation_validation.json",
        "evaluation/evaluation_test.json",
    }

    if model_type == "TwoTowerNN":
        assert len(tracking.get_metric_history(tracking_run_id, "epoch.train_loss")) == 2

    anchor = datetime(2011, 8, 3, 10)
    run = resolve_run(settings, run_id)
    inputs = load_supervised_inputs(run, settings, None, None, None)
    serving_rows = build_prediction_pairs(inputs, settings, "007", anchor)
    validation = run_artifacts / "supervised" / "validation"
    exported_rows = pl.read_parquet(validation / "pairs" / "2011-08.parquet").filter(
        pl.col("anchor_timestamp") == anchor,
        pl.col("customer_id") == "007",
    )
    assert_frame_equal(serving_rows.sort("product_id"), exported_rows.drop("label").sort("product_id"))

    requests = tmp_path / "requests.csv"
    requests.write_text(f"customer_id,anchor_timestamp\n007,{anchor.isoformat()}\n007,\n")
    output = tmp_path / "predictions.parquet"
    assert main([*args, "predict-batch", str(requests), str(output), "--model-dir", str(bundle)]) == 0
    batch = pl.read_parquet(output).to_dicts()

    if model_type == "TwoTowerNN":
        override.write_text(override.read_text() + f"paths:\n  model_dir: {json.dumps(str(bundle))}\n")
        default_output = tmp_path / "default_predictions.parquet"
        assert main([*args, "predict-batch", str(requests), str(default_output)]) == 0
        assert pl.read_parquet(default_output).to_dicts() == batch
        monkeypatch.delenv("RETAILAI_MODEL_DIR", raising=False)
    else:
        monkeypatch.setenv("RETAILAI_MODEL_DIR", str(bundle))
    monkeypatch.setenv("RETAILAI_CONFIG", args[1])
    monkeypatch.setenv("RETAILAI_OVERRIDE", str(override))
    monkeypatch.delenv("RETAILAI_RUN_ID", raising=False)

    with TestClient(app) as client:
        assert client.get("/ready").json() == {"status": "ready", "dataset_run_id": run_id}
        for request, prediction in zip(
            [{"customer_id": "007", "anchor_timestamp": anchor.isoformat()}, {"customer_id": "007"}],
            batch,
            strict=True,
        ):
            response = client.post("/predict", json=request)
            assert response.status_code == 200
            assert response.json()["product_ids"] == prediction["product_ids"]
            assert 0 < len(prediction["product_ids"]) <= top_k
        assert batch[1]["prediction_timestamp"] == datetime(2011, 10, 2, 10)
        assert (
            client.post(
                "/predict", json={"customer_id": "007", "anchor_timestamp": "2010-12-01T10:00:00"}
            ).status_code
            == 422
        )


def test_export_detects_missing_pair_shard(settings: Settings, prepared_run) -> None:
    _, run_id = prepared_run
    export = export_supervised_preprocessed_data(settings, Split.VALIDATION, run_id=run_id)
    next((export / "pairs").glob("*.parquet")).unlink()
    with pytest.raises(ValueError, match="Incomplete supervised export"):
        export_supervised_preprocessed_data(settings, Split.VALIDATION, run_id=run_id)


def test_failed_export_cleans_staging_and_can_be_retried(settings: Settings, prepared_run) -> None:
    _, run_id = prepared_run
    root = settings.paths.artifact_dir / run_id / "supervised"
    with (
        patch("retailai.data.supervised.write_parquet", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        export_supervised_preprocessed_data(settings, Split.TRAIN, run_id=run_id)
    assert list(root.iterdir()) == []
    assert export_supervised_preprocessed_data(settings, Split.TRAIN, run_id=run_id).is_dir()


def test_export_rejects_invalid_ratio(settings: Settings) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        export_supervised_preprocessed_data(settings, Split.TRAIN, negatives_per_positive=0)


def test_training_without_retrieved_positives_publishes_nothing(
    settings: Settings,
    fixture_workbook: Path,
) -> None:
    from retailai.data.pipeline import prepare

    run = prepare(settings, offline=True)
    with pytest.raises(ValueError, match="insufficient labeled candidate rows"):
        export_supervised_preprocessed_data(settings, Split.TRAIN, run_id=run.name)
    output = settings.paths.artifact_dir / run.name / "supervised"
    assert list(output.iterdir()) == []
