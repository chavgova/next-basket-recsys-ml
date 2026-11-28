from datetime import datetime

import polars as pl

from retailai.features.customer import customer_features
from retailai.features.interaction import interaction_features
from retailai.features.product import product_features


def feature_snapshot(
    events_df: pl.DataFrame,
    event_items_df: pl.DataFrame,
    clean_df: pl.DataFrame,
    cutoff: datetime,
) -> dict[str, pl.DataFrame]:
    events_before_df = events_df.filter(pl.col("event_timestamp") < cutoff)
    items_before_df = event_items_df.filter(pl.col("event_timestamp") < cutoff)
    lines_before_df = clean_df.filter(pl.col("invoice_completed_at") < cutoff)
    snapshots = {
        "customer_features": customer_features(events_before_df, items_before_df, cutoff),
        "product_features": product_features(items_before_df, lines_before_df, cutoff),
        "interaction_features": interaction_features(items_before_df, cutoff),
    }
    return {name: frame.with_columns(pl.lit(cutoff).alias("feature_cutoff")) for name, frame in snapshots.items()}
