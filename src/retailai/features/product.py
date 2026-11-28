from datetime import datetime

import polars as pl


def product_features(items_df: pl.DataFrame, lines_df: pl.DataFrame, as_of: datetime) -> pl.DataFrame:
    descriptions_df = (
        lines_df.drop_nulls("description")
        .group_by("product_id", "description")
        .len()
        .sort(["product_id", "len", "description"], descending=[False, True, False])
        .group_by("product_id")
        .agg(
            pl.col("description").first().alias("canonical_description"),
            pl.len().alias("description_variants"),
        )
    )
    return (
        items_df.group_by("product_id")
        .agg(
            pl.col("event_timestamp").min().alias("first_event"),
            pl.col("event_timestamp").max().alias("last_event"),
            pl.len().alias("purchase_events"),
            pl.col("customer_id").n_unique().alias("distinct_customers"),
            pl.col("units").sum().alias("units"),
            pl.col("gross_sales").sum().alias("gross_sales"),
        )
        .join(descriptions_df, on="product_id", how="left", validate="1:1")
        .with_columns(
            (pl.lit(as_of) - pl.col("last_event")).dt.total_seconds().alias("recency_seconds"),
            pl.col("description_variants").fill_null(0),
        )
        .sort("product_id")
    )
