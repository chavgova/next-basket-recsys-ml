from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest
from fastapi.testclient import TestClient

from retailai.api.app import create_app
from retailai.artifacts.manifest import read_json
from retailai.cli import main
from retailai.config import Settings
from retailai.contracts import Split
from retailai.data.supervised import export_supervised_preprocessed_data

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

    assert main([*arguments, "ingest", "--offline"]) == 0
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

    assert main([*arguments, "evaluate", "--run-id", run_id]) == 0
    report_dir = settings.paths.artifact_dir / run_id
    report = read_json(report_dir / "validation_baselines.json")
    assert report["contexts"] == 1
    assert len(report["metrics"]) == 15
    assert not (report_dir / "test_baselines.json").exists()
    assert main([*arguments, "evaluate-test", "--run-id", run_id]) == 0
    assert read_json(report_dir / "test_baselines.json")["contexts"] == 1

    batch_output = tmp_path / "batch.parquet"
    assert main([*arguments, "predict-batch", str(BATCH_FIXTURE), str(batch_output), "--top-k", "3"]) == 0
    batch_df = pl.read_parquet(batch_output)
    with TestClient(create_app(settings)) as client:
        assert client.get("/ready").json() == {"status": "ready", "dataset_run_id": run_id}
        for prediction in batch_df.iter_rows(named=True):
            response = client.post(
                "/predict",
                json={
                    "customer_id": prediction["customer_id"],
                    "anchor_timestamp": "2011-08-01T00:00:00",
                    "top_k": 3,
                },
            )
            assert response.status_code == 200
            api_prediction = response.json()
            assert api_prediction["dataset_run_id"] == run_id
            assert api_prediction["recommendations"] == prediction["recommendations"]
            assert api_prediction["baseline"] == prediction["baseline"]
        invalid = client.post("/predict", json={"customer_id": "00001", "top_k": 999})
        assert invalid.status_code == 422


def test_api_reports_unavailable_artifacts(settings: Settings) -> None:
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
    def sale(invoice: str, day: str, sku: str, customer: str = "001") -> tuple[object, ...]:
        return invoice, sku, sku, 1, datetime.fromisoformat(day), 2, customer, "UK"

    write_workbook(
        settings.paths.workbook,
        [
            [
                sale("A1", "2010-12-01T10:00:00", "10001"),
                sale("A1", "2010-12-01T10:00:00", "10002"),
                sale("A2", "2010-12-02T10:00:00", "10001"),
                sale("B1", "2010-12-02T11:00:00", "10003", "002"),
                sale("A3", "2010-12-02T12:00:00", "10001"),
                sale("A4", "2011-01-03T10:00:00", "10001"),
            ],
            [
                sale("A5", "2011-08-01T10:00:00", "10001"),
                sale("A6", "2011-08-03T10:00:00", "10001"),
                sale("A6", "2011-08-03T10:00:00", "10004"),
                sale("A7", "2011-08-04T10:00:00", "10005"),
                sale("A8", "2011-10-01T10:00:00", "10001"),
                sale("A9", "2011-10-02T10:00:00", "10001"),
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
