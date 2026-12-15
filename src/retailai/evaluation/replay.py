import json
import logging
import os
from http.client import HTTPException
from math import isfinite
from pathlib import Path
from threading import Event
from time import sleep
from urllib.request import Request, urlopen

import polars as pl
from prometheus_client import CollectorRegistry, Gauge, start_http_server

from retailai.artifacts.manifest import read_json
from retailai.config import configure_resources, load_settings
from retailai.contracts import Split
from retailai.data.pipeline import resolve_run
from retailai.evaluation.model_eval import hit_rate_at_k, precision_at_k, recall_at_k

LOGGER = logging.getLogger(__name__)
API_URL = "http://retailai-api:8000"


def replay_checkouts(
    contexts: pl.DataFrame, run_id: str, top_k: int, delay: float, registry: CollectorRegistry
) -> None:
    checkouts = Gauge(
        "retailai_replay_checkouts", "Checkout counts for the current replay", ["status"], registry=registry
    )
    quality = Gauge(
        "retailai_replay_basket_score", "Mean score across successful predictions", ["metric"], registry=registry
    )
    completed = Gauge(
        "retailai_replay_completed", "Whether the replay finished attempting all rows", registry=registry
    )

    checkouts.labels(status="total").set(contexts.height)
    scored = checkouts.labels(status="scored")
    failed = checkouts.labels(status="failed")
    metrics = {"precision": precision_at_k, "recall": recall_at_k, "hit_rate": hit_rate_at_k}

    sums = dict.fromkeys(metrics, 0.0)
    success_count = 0
    failure_count = 0

    for index, (customer_id, anchor, products) in enumerate(contexts.iter_rows(), start=1):
        request = Request(
            f"{API_URL}/predict",
            data=json.dumps({"customer_id": customer_id, "anchor_timestamp": anchor.isoformat()}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=20) as response:
                prediction = json.load(response)

            if not isinstance(prediction, dict) or prediction.get("customer_id") != customer_id:
                raise ValueError("Unexpected prediction response")

            predicted = prediction.get("product_ids")

            if not isinstance(predicted, list) or not all(isinstance(sku, str) for sku in predicted):
                raise ValueError("Missing or invalid predicted product IDs")
            target = set(products)
            # calculating metrics scores
            scores = {name: metric(predicted, target, top_k) for name, metric in metrics.items()}

        except (OSError, HTTPException, ValueError) as error:
            failure_count += 1
            failed.set(failure_count)
            LOGGER.warning("Checkout request %d failed (%s)", index, type(error).__name__)
        else:
            success_count += 1
            for name, score in scores.items():
                sums[name] += score
                quality.labels(metric=name).set(sums[name] / success_count)
            scored.set(success_count)

        if index % 25 == 0:
            LOGGER.info(
                "Attempted %d/%d checkouts, scored %d, failed %d",
                index,
                contexts.height,
                success_count,
                failure_count,
            )
        if delay and index < contexts.height:
            sleep(delay)

    completed.set(1)
    LOGGER.info("Replay done!! Scored %d/%d checkouts, failed %d", success_count, contexts.height, failure_count)
    if success_count:
        for name, total in sums.items():
            LOGGER.info("%s@%d = %.4f ", name, top_k, total / success_count)


def main() -> None:

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    limit = int(os.environ.get("REPLAY_LIMIT", "0"))
    delay = float(os.environ.get("REPLAY_DELAY", "0.25"))

    if limit < 0 or delay < 0 or not isfinite(delay):
        raise ValueError("REPLAY_LIMIT and REPLAY_DELAY must be nonnegative (limit 0 means all rows)")

    override = os.environ.get("RETAILAI_OVERRIDE")
    settings = load_settings(Path("configs/base.yaml"), Path(override) if override else None)
    configure_resources(settings)

    model_dir = os.environ.get("RETAILAI_MODEL_DIR")
    bundle = Path(model_dir) if model_dir else settings.paths.model_dir

    if bundle is None:
        raise ValueError("Oh noo.. No API model bundle configured for replay")
    manifest = read_json(bundle / "manifest.json")

    with urlopen(f"{API_URL}/ready", timeout=10) as response:
        ready = json.load(response)

    if ready["dataset_run_id"] != manifest["dataset_run_id"]:
        raise ValueError("opps.. API dataset run does not match the replay bundle")
    run = resolve_run(settings, manifest["dataset_run_id"])

    contexts = (
        pl.scan_parquet(run / "contexts.parquet")
        .filter((pl.col("target_split") == Split.TEST.value) & pl.col("deployment_eligible"))
        .sort("anchor_timestamp", "customer_id")
        .select("customer_id", "anchor_timestamp", "target_product_ids")
    )
    rows = (contexts.head(limit) if limit else contexts).collect()

    if rows.is_empty():
        raise ValueError("Oh noo.. API dataset has no deployment-eligible test checkouts")

    registry = CollectorRegistry()
    start_http_server(8000, registry=registry)
    LOGGER.info("Replaying %d test checkouts for dataset %s at K=%d", rows.height, run.name, manifest["top_k"])

    replay_checkouts(rows, run.name, manifest["top_k"], delay, registry)
    # keeping the final scores available to prometheus until the pod is removed
    Event().wait()


if __name__ == "__main__":
    main()
