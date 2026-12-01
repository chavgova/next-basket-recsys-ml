from datetime import datetime, timedelta

import polars as pl

from retailai.features.temporal import elapsed_days


def feature_product_event_count() -> pl.Expr:
    return pl.len().alias("product_event_count")


def feature_product_event_count_90d(as_of: datetime) -> pl.Expr:
    return (
        pl.col("event_timestamp")
        .is_between(as_of - timedelta(days=90), as_of)
        .sum()
        .alias("product_event_count_90d")
    )


def feature_product_unique_customers() -> pl.Expr:
    return pl.col("customer_id").n_unique().alias("product_unique_customers")


def feature_product_age_days(as_of: datetime) -> pl.Expr:
    return elapsed_days(pl.lit(as_of) - pl.col("first_event")).alias("product_age_days")


def feature_product_last_price() -> pl.Expr:
    return (
        pl.col("unit_price")
        .sort_by("invoice_completed_at", "invoice_timestamp", "invoice_id", "unit_price")
        .last()
        .alias("product_last_price")
    )


def calculate_product_features(items_df: pl.DataFrame, lines_df: pl.DataFrame, as_of: datetime) -> pl.DataFrame:
    items_df = items_df.filter(pl.col("event_timestamp") <= as_of)
    lines_df = lines_df.filter(pl.col("invoice_completed_at") <= as_of)
    descriptions_df = (
        lines_df.drop_nulls("description")
        .group_by("product_id", "description")
        .len()
        .sort(["product_id", "len", "description"], descending=[False, True, False])
        .group_by("product_id")
        .agg(pl.col("description").first().alias("canonical_description"), pl.len().alias("description_variants"))
    )
    prices_df = lines_df.group_by("product_id").agg(feature_product_last_price())
    return (
        items_df.group_by("product_id")
        .agg(
            pl.col("event_timestamp").min().alias("first_event"),
            pl.col("event_timestamp").max().alias("last_event"),
            feature_product_event_count(),
            feature_product_event_count_90d(as_of),
            feature_product_unique_customers(),
            pl.col("units").sum().alias("units"),
            pl.col("gross_sales").sum().alias("gross_sales"),
        )
        .join(descriptions_df, on="product_id", how="left", validate="1:1")
        .join(prices_df, on="product_id", how="left", validate="1:1")
        .with_columns(
            feature_product_age_days(as_of),
            (pl.lit(as_of) - pl.col("last_event")).dt.total_seconds().alias("recency_seconds"),
            pl.col("description_variants").fill_null(0),
            pl.col("product_event_count").alias("purchase_events"),
            pl.col("product_unique_customers").alias("distinct_customers"),
        )
        .sort("product_id")
    )


product_features = calculate_product_features
