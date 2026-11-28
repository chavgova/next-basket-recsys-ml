from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

from retailai.api.app import create_app
from retailai.artifacts.manifest import read_json
from retailai.cli import main
from retailai.config import Settings

BATCH_FIXTURE = Path(__file__).parents[1] / "fixtures" / "batch_requests.csv"


def test_workbook_to_cli_batch_and_http(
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
    with pytest.raises(SystemExit) as rejected:
        main([*arguments, "evaluate-test"])
    assert rejected.value.code == 2
    assert main([*arguments, "evaluate-test", "--confirm"]) == 0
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
