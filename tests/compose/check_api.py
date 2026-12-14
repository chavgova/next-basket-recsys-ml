import json
from pathlib import Path

import httpx2


def test_airflow_model_serves_predictions() -> None:
    bundle = Path("/app/artifacts/testing/model")
    manifest = json.loads((bundle / "manifest.json").read_text())
    report = json.loads((bundle / "evaluation_validation.json").read_text())
    run_id = manifest["dataset_run_id"]

    assert report["dataset_run_id"] == run_id
    assert report["checkouts"] == 2

    with httpx2.Client(base_url="http://api:8000", timeout=10) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json() == {"status": "ready", "dataset_run_id": run_id}

        response = client.post("/predict", json={"customer_id": "007", "anchor_timestamp": "2011-08-03T10:00:00"})
        assert response.status_code == 200
        assert response.json() == {
            "dataset_run_id": run_id,
            "customer_id": "007",
            "prediction_timestamp": "2011-08-03T10:00:00",
            "product_ids": ["10001", "10002", "10004"],
        }
        assert client.post("/predict", json={"customer_id": "unknown"}).status_code == 422

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert 'retailai_prediction_requests_total{status="200"} 1.0' in metrics.text
        assert 'retailai_prediction_requests_total{status="422"} 1.0' in metrics.text
        assert "retailai_prediction_duration_seconds_count 2.0" in metrics.text
        assert "retailai_model_ready 1.0" in metrics.text
