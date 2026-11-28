from datetime import datetime

import polars as pl


def interaction_features(items_df: pl.DataFrame, as_of: datetime) -> pl.DataFrame:
    return (
        items_df.group_by("customer_id", "product_id")
        .agg(
            pl.len().alias("purchase_events"),
            pl.col("event_timestamp").min().alias("first_purchase"),
            pl.col("event_timestamp").max().alias("last_purchase"),
            pl.col("units").sum().alias("units"),
            pl.col("gross_sales").sum().alias("gross_sales"),
        )
        .with_columns((pl.lit(as_of) - pl.col("last_purchase")).dt.total_seconds().alias("recency_seconds"))
        .sort("customer_id", "product_id")
    )
