from datetime import datetime

import polars as pl

from retailai.features.customer import calculate_customer_features
from retailai.features.interaction import calculate_interaction_features
from retailai.features.product import calculate_product_features
from retailai.features.temporal import calculate_temporal_features


def feature_snapshot(
    events_df: pl.DataFrame,
    event_items_df: pl.DataFrame,
    clean_df: pl.DataFrame,
    cutoff: datetime,
    *,
    include_anchor: bool = False,
    candidate_pairs_df: pl.DataFrame | None = None,
) -> dict[str, pl.DataFrame]:

    def observed(timestamp: str) -> pl.Expr:
        column = pl.col(timestamp)
        return column <= cutoff if include_anchor else column < cutoff

    events_before_df = events_df.filter(observed("event_timestamp"))
    items_before_df = event_items_df.filter(observed("event_timestamp"))
    lines_before_df = clean_df.filter(observed("invoice_completed_at"))
    snapshots = {
        "customer_features": calculate_customer_features(events_before_df, items_before_df, cutoff),
        "product_features": calculate_product_features(items_before_df, lines_before_df, cutoff),
        "interaction_features": calculate_interaction_features(
            items_before_df, cutoff, candidate_pairs_df=candidate_pairs_df
        ),
    }
    snapshots = {
        name: frame.with_columns(pl.lit(cutoff).alias("feature_cutoff")) for name, frame in snapshots.items()
    }
    if include_anchor:
        snapshots["temporal_features"] = calculate_temporal_features(
            pl.select(pl.lit(cutoff).alias("anchor_timestamp"))
        )
    return snapshots
