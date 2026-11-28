from datetime import datetime, timedelta

import polars as pl

from retailai.config import Temporal
from retailai.contracts import Split


def target_split(timestamp: str, temporal: Temporal) -> pl.Expr:
    return (
        pl.when(pl.col(timestamp) < temporal.train_cutoff)
        .then(pl.lit(Split.TRAIN.value))
        .when(pl.col(timestamp) < temporal.selection_cutoff)
        .then(pl.lit(Split.VALIDATION.value))
        .otherwise(pl.lit(Split.TEST.value))
    )


def build_contexts(events_df: pl.DataFrame, temporal: Temporal) -> pl.DataFrame:
    return (
        events_df.with_columns(
            pl.col("event_timestamp")
            .shift()
            .over("customer_id", order_by="event_timestamp")
            .alias("anchor_timestamp"),
            (pl.col("event_timestamp").cum_count().over("customer_id", order_by="event_timestamp") - 1).alias(
                "prior_events"
            ),
        )
        .filter(pl.col("anchor_timestamp").is_not_null())
        .rename({"event_timestamp": "target_timestamp", "product_ids": "target_product_ids"})
        .with_columns(
            target_split("target_timestamp", temporal).alias("target_split"),
            (
                (pl.col("target_timestamp") - pl.col("anchor_timestamp")).dt.total_microseconds() / 86_400_000_000
            ).alias("gap_days"),
        )
        .with_columns(
            pl.when(pl.col("target_split") == Split.TRAIN.value)
            .then(True)
            .when(pl.col("target_split") == Split.VALIDATION.value)
            .then(pl.col("anchor_timestamp") >= temporal.train_cutoff)
            .otherwise(pl.col("anchor_timestamp") >= temporal.selection_cutoff)
            .alias("deployment_eligible")
        )
        .select(
            "customer_id",
            "anchor_timestamp",
            "target_timestamp",
            "target_product_ids",
            "prior_events",
            "gap_days",
            "target_split",
            "deployment_eligible",
        )
        .sort("target_timestamp", "customer_id")
    )


def feature_reference_end(events_df: pl.DataFrame, temporal: Temporal) -> datetime:
    first_timestamp = events_df["event_timestamp"].min()

    if not isinstance(first_timestamp, datetime):
        raise ValueError("No purchase events are available to define the feature-reference period")

    reference_end = datetime.combine(first_timestamp.date(), datetime.min.time()) + timedelta(
        days=temporal.feature_reference_days
    )

    if reference_end >= temporal.train_cutoff:
        raise ValueError("The feature-reference period must end before the training cutoff")
    return reference_end
