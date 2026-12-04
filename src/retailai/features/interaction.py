from datetime import datetime

import polars as pl

from retailai.contracts import EVENT_KEY
from retailai.features.temporal import elapsed_days

PAIR_KEY = ("customer_id", "product_id")


def feature_purchased_before() -> pl.Expr:
    return (pl.col("customer_product_event_count") > 0).alias("purchased_before")


def feature_customer_product_event_count() -> pl.Expr:
    return pl.len().alias("customer_product_event_count")


def feature_customer_product_frequency() -> pl.Expr:
    return (pl.len() / pl.col("_customer_events").first()).alias("customer_product_frequency")


def feature_customer_product_recency_days(as_of: datetime) -> pl.Expr:
    return elapsed_days(pl.lit(as_of) - pl.col("last_purchase")).alias("customer_product_recency_days")


def feature_product_in_last_event() -> pl.Expr:
    return (
        (pl.col("_event_number").max() == pl.col("_customer_events").first())
        .fill_null(False)
        .alias("product_in_last_event")
    )


def feature_customer_product_count_last_3() -> pl.Expr:
    return (
        ((pl.col("_customer_events") - pl.col("_event_number")) < 3).sum().alias("customer_product_count_last_3")
    )


def feature_customer_product_mean_reorder_days() -> pl.Expr:
    num_purchases = pl.col("customer_product_event_count").cast(pl.Int64)
    span_days = elapsed_days(pl.col("last_purchase") - pl.col("first_purchase"))
    return (
        pl.when(num_purchases >= 2)
        .then(span_days / (num_purchases - 1))
        .alias("customer_product_mean_reorder_days")
    )


def feature_reorder_interval_available() -> pl.Expr:
    return (pl.col("customer_product_event_count") >= 2).alias("reorder_interval_available")


def build_interaction_history(events_df: pl.DataFrame, items_df: pl.DataFrame) -> pl.DataFrame:
    event_numbers_df = events_df.select(*EVENT_KEY).with_columns(
        pl.col("event_timestamp")
        .cum_count()
        .over("customer_id", order_by="event_timestamp")
        .cast(pl.Int64)
        .alias("_event_number")
    )
    return (
        items_df.select(*EVENT_KEY, "product_id")
        .join(event_numbers_df, on=EVENT_KEY, validate="m:1")
        .sort("event_timestamp")
        .with_columns(
            pl.col("event_timestamp").cum_count().over(*PAIR_KEY).alias("customer_product_event_count"),
            pl.col("event_timestamp").first().over(*PAIR_KEY).alias("first_purchase"),
            pl.col("_event_number").shift(1).over(*PAIR_KEY).alias("_previous_1"),
            pl.col("_event_number").shift(2).over(*PAIR_KEY).alias("_previous_2"),
        )
        .rename({"event_timestamp": "last_purchase"})
    )


def attach_interaction_features(
    pairs_df: pl.DataFrame,
    history_df: pl.DataFrame,
) -> pl.DataFrame:
    anchor_event = pl.col("history_event_count").cast(pl.Int64)
    count = pl.col("customer_product_event_count")
    recent_positions = ("_event_number", "_previous_1", "_previous_2")
    # Use the latest interaction at or before checkout.
    return (
        pairs_df.sort("anchor_timestamp")
        .join_asof(
            history_df,
            left_on="anchor_timestamp",
            right_on="last_purchase",
            by=list(PAIR_KEY),
            strategy="backward",
            check_sortedness=False,
        )
        .with_columns(count.fill_null(0))
        .with_columns(
            feature_purchased_before(),
            (count / anchor_event).alias("customer_product_frequency"),
            elapsed_days(pl.col("anchor_timestamp") - pl.col("last_purchase")).alias(
                "customer_product_recency_days"
            ),
            (pl.col("_event_number") == anchor_event).fill_null(False).alias("product_in_last_event"),
            pl.sum_horizontal(
                [
                    ((anchor_event - pl.col(position)) < 3).fill_null(False).cast(pl.UInt8)
                    for position in recent_positions
                ]
            ).alias("customer_product_count_last_3"),
            feature_customer_product_mean_reorder_days(),
            feature_reorder_interval_available(),
        )
        .drop("first_purchase", "last_purchase", *recent_positions)
    )


def calculate_interaction_features(
    items_df: pl.DataFrame,
    as_of: datetime,
    *,
    candidate_pairs_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    items_df = items_df.filter(pl.col("event_timestamp") <= as_of)
    events_df = (
        items_df.select(*EVENT_KEY)
        .unique()
        .with_columns(
            pl.col("event_timestamp").rank("ordinal").over("customer_id").alias("_event_number"),
            pl.len().over("customer_id").alias("_customer_events"),
        )
    )
    interactions_df = (
        items_df.join(events_df, on=EVENT_KEY, validate="m:1")
        .group_by(*PAIR_KEY)
        .agg(
            feature_customer_product_event_count(),
            pl.col("event_timestamp").min().alias("first_purchase"),
            pl.col("event_timestamp").max().alias("last_purchase"),
            pl.col("units").sum().alias("units"),
            pl.col("gross_sales").sum().alias("gross_sales"),
            feature_customer_product_frequency(),
            feature_product_in_last_event(),
            feature_customer_product_count_last_3(),
        )
    )
    if candidate_pairs_df is not None:
        interactions_df = (
            candidate_pairs_df.select(*PAIR_KEY)
            .unique()
            .join(interactions_df, on=PAIR_KEY, how="left", validate="1:1")
            .with_columns(
                pl.col(
                    "customer_product_event_count",
                    "customer_product_frequency",
                    "customer_product_count_last_3",
                    "units",
                    "gross_sales",
                ).fill_null(0),
                pl.col("product_in_last_event").fill_null(False),
            )
        )
    return interactions_df.with_columns(
        pl.col("customer_product_event_count").alias("purchase_events"),
        feature_purchased_before(),
        feature_reorder_interval_available(),
        feature_customer_product_recency_days(as_of),
        (pl.lit(as_of) - pl.col("last_purchase")).dt.total_seconds().alias("recency_seconds"),
        feature_customer_product_mean_reorder_days(),
    ).sort(*PAIR_KEY)
