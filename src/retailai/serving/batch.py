from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import polars as pl

from retailai.artifacts.manifest import write_parquet
from retailai.contracts import TIMESTAMP_DTYPE
from retailai.serving.predictor import Predictor

PREDICTION_SCHEMA = {
    "customer_id": pl.String(),
    "prediction_timestamp": TIMESTAMP_DTYPE,
    "product_ids": pl.List(pl.String),
}


def predict_batch(
    predictor: Predictor,
    requests_path: Path,
    output_path: Path,
) -> None:
    requests_df = pl.read_csv(
        requests_path, schema_overrides={"customer_id": pl.String, "anchor_timestamp": pl.String}
    )
    if "customer_id" not in requests_df.columns:
        raise ValueError("Batch requests require a customer_id column")
    if "anchor_timestamp" not in requests_df.columns:
        requests_df = requests_df.with_columns(pl.lit(None, dtype=pl.String).alias("anchor_timestamp"))
    rows = []
    for customer_id, anchor in requests_df.select("customer_id", "anchor_timestamp").iter_rows():
        if customer_id is None:
            raise ValueError("Batch requests cannot contain a missing customer_id")
        timestamp = datetime.fromisoformat(anchor) if anchor is not None else None
        rows.append(asdict(predictor.predict(customer_id, anchor=timestamp)))
    write_parquet(output_path, pl.DataFrame(rows, schema=PREDICTION_SCHEMA))
