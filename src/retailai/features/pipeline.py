from datetime import datetime, timedelta

import polars as pl

from retailai.config import Settings
from retailai.features.clustering import Embedder, FeatureClusters, customer_matrix, fit_clusters
from retailai.features.customer import (
    CUSTOMER_CLUSTER_INPUTS,
    CUSTOMER_CLUSTER_LOG_FEATURES,
    calculate_customer_features,
)
from retailai.features.interaction import calculate_interaction_features
from retailai.features.minilm import DIMENSIONS, ENCODER_CONFIG
from retailai.features.product import calculate_product_features, normalized_product_names
from retailai.features.temporal import calculate_temporal_features


def fit_feature_clusters(
    events_df: pl.DataFrame,
    event_items_df: pl.DataFrame,
    clean_df: pl.DataFrame,
    cutoff: datetime,
    settings: Settings,
    embed: Embedder,
) -> FeatureClusters:

    start = cutoff - timedelta(days=settings.temporal.feature_reference_days)
    events_df = events_df.filter(pl.col("event_timestamp").is_between(start, cutoff, closed="left"))
    event_items_df = event_items_df.filter(pl.col("event_timestamp").is_between(start, cutoff, closed="left"))
    clean_df = clean_df.filter(pl.col("invoice_completed_at").is_between(start, cutoff, closed="left"))
    customer_df = calculate_customer_features(events_df, event_items_df, cutoff)
    product_df = calculate_product_features(event_items_df, clean_df, cutoff)
    descriptions = sorted(set(normalized_product_names(product_df)) - {""})

    customer = fit_clusters(
        customer_matrix(customer_df, CUSTOMER_CLUSTER_INPUTS, CUSTOMER_CLUSTER_LOG_FEATURES),
        k=settings.features.customer_clusters_k,
        seed=settings.run.seed,
        fitted_until=cutoff,
        feature_order=CUSTOMER_CLUSTER_INPUTS,
        log1p_features=CUSTOMER_CLUSTER_LOG_FEATURES,
        standardize=True,
        threads=settings.run.polars_threads,
    )
    product = fit_clusters(
        embed(descriptions),
        k=settings.features.product_semantic_clusters_k,
        seed=settings.run.seed,
        fitted_until=cutoff,
        feature_order=tuple(f"minilm_{i:03d}" for i in range(DIMENSIONS)),
        threads=settings.run.polars_threads,
    )
    return FeatureClusters(
        customer=customer,
        product=product,
        customer_window_days=settings.temporal.feature_reference_days,
        product_encoder=ENCODER_CONFIG,
    )


def feature_snapshot(
    events_df: pl.DataFrame,
    event_items_df: pl.DataFrame,
    clean_df: pl.DataFrame,
    cutoff: datetime,
    *,
    include_anchor: bool = False,
    candidate_pairs_df: pl.DataFrame | None = None,
    clusters: FeatureClusters | None = None,
    embed: Embedder | None = None,
) -> dict[str, pl.DataFrame]:
    def observed(timestamp: str) -> pl.Expr:
        column = pl.col(timestamp)
        return column <= cutoff if include_anchor else column < cutoff

    events_before_df = events_df.filter(observed("event_timestamp"))
    items_before_df = event_items_df.filter(observed("event_timestamp"))
    lines_before_df = clean_df.filter(observed("invoice_completed_at"))
    snapshots = {
        "customer_features": calculate_customer_features(
            events_before_df,
            items_before_df,
            cutoff,
            cluster_model=clusters.customer if clusters else None,
            cluster_window_days=clusters.customer_window_days if clusters else 90,
        ),
        "product_features": calculate_product_features(
            items_before_df,
            lines_before_df,
            cutoff,
            cluster_model=clusters.product if clusters else None,
            embed=embed,
        ),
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
