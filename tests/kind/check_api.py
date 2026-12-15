import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import polars as pl

from retailai.config import load_settings

service = "http://retailai-api:8000"


def get_json(url: str) -> dict:
    with urlopen(url, timeout=10) as response:
        return json.load(response)


override = os.environ.get("RETAILAI_OVERRIDE")
settings = load_settings(Path("configs/base.yaml"), Path(override) if override else None)
model_dir = os.environ.get("RETAILAI_MODEL_DIR")
bundle = Path(model_dir) if model_dir else settings.paths.model_dir
assert bundle is not None

manifest = json.loads((bundle / "manifest.json").read_text())
run_id = manifest["dataset_run_id"]
contexts = pl.read_parquet(settings.paths.dataset_dir / "runs" / run_id / "contexts.parquet")
customer, anchor = (
    contexts.filter((pl.col("target_split") == "validation") & pl.col("deployment_eligible"))
    .select("customer_id", "anchor_timestamp")
    .row(0)
)
assert get_json(service + "/health") == {"status": "ok"}
expected_ready = {"status": "ready", "dataset_run_id": run_id}
assert get_json(service + "/ready") == expected_ready
assert get_json("http://127.0.0.1:8000/ready") == expected_ready


def predict(endpoint: str) -> dict:
    request = Request(
        endpoint + "/predict",
        data=json.dumps({"customer_id": customer, "anchor_timestamp": anchor.isoformat()}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=20) as response:
        return json.load(response)


prediction = predict("http://127.0.0.1:8000")
assert predict(service) == prediction

assert prediction["dataset_run_id"] == run_id
assert prediction["customer_id"] == customer
assert 0 < len(prediction["product_ids"]) <= manifest["top_k"]
print(json.dumps(prediction, sort_keys=True))
