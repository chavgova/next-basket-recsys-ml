from datetime import datetime

import polars as pl


def customer_features(events_df: pl.DataFrame, items_df: pl.DataFrame, as_of: datetime) -> pl.DataFrame:
    event_summary_df = events_df.group_by("customer_id").agg(
        pl.col("event_timestamp").min().alias("first_event"),
        pl.col("event_timestamp").max().alias("last_event"),
        pl.len().alias("historical_events"),
        pl.col("gross_sales").sum().alias("gross_sales"),
        pl.col("event_size").mean().alias("mean_basket_size"),
    )
    return (
        event_summary_df.join(
            items_df.group_by("customer_id").agg(pl.col("product_id").n_unique().alias("distinct_products")),
            on="customer_id",
            validate="1:1",
        )
        .with_columns((pl.lit(as_of) - pl.col("last_event")).dt.total_seconds().alias("recency_seconds"))
        .sort("customer_id")
    )


def customer_anchor_features(events_df: pl.DataFrame, contexts_df: pl.DataFrame) -> pl.DataFrame:
    ordered_df = events_df.with_columns(
        pl.col("event_timestamp")
        .cum_count()
        .over("customer_id", order_by="event_timestamp")
        .alias("historical_events"),
        pl.col("gross_sales")
        .cum_sum()
        .over("customer_id", order_by="event_timestamp")
        .alias("gross_sales_to_anchor"),
        pl.col("event_size").cum_sum().over("customer_id", order_by="event_timestamp").alias("_item_count"),
        pl.col("event_timestamp").shift().over("customer_id", order_by="event_timestamp").alias("_last_event"),
    ).with_columns(
        (pl.col("_item_count") / pl.col("historical_events")).alias("mean_basket_size"),
        (pl.col("event_timestamp") - pl.col("_last_event")).dt.total_seconds().alias("prior_gap_seconds"),
    )
    return contexts_df.select("customer_id", "anchor_timestamp").join(
        ordered_df.select(
            "customer_id",
            pl.col("event_timestamp").alias("anchor_timestamp"),
            "historical_events",
            "gross_sales_to_anchor",
            "mean_basket_size",
            "prior_gap_seconds",
        ),
        on=["customer_id", "anchor_timestamp"],
        how="inner",
        validate="1:1",
        maintain_order="left",
    )


def feature_history_event_count(events_df: pl.DataFrame, as_of: datetime, customer_id: int):
    num_customers_hist_events = (
        events_df.filter(pl.col("event_timestamp") <= as_of)
        .group_by("customer_id")
        .agg(pl.col("invoice_id").n_unique().alias("num_customer_hist_events"))
    )
    return num_customers_hist_events
