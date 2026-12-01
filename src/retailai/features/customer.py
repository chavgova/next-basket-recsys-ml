from datetime import datetime, timedelta

import numpy as np
import polars as pl

from retailai.contracts import EVENT_KEY
from retailai.features.clustering import ClusterTransform, customer_matrix
from retailai.features.temporal import calculate_temporal_features, elapsed_days

CUSTOMER_FEATURES = (
    "history_event_count",
    "customer_tenure_days",
    "customer_total_spend",
    "customer_mean_event_value",
    "customer_mean_basket_size",
    "customer_unique_skus",
    "customer_repeat_ratio",
    "customer_mean_gap_days",
    "customer_median_gap_days",
    "cadence_available",
)


def feature_history_event_count() -> pl.Expr:
    return (
        pl.col("event_timestamp")
        .cum_count()
        .over("customer_id", order_by="event_timestamp")
        .alias("history_event_count")
    )


def feature_customer_tenure_days() -> pl.Expr:
    return elapsed_days(pl.col("event_timestamp") - pl.col("first_event")).alias("customer_tenure_days")


def feature_customer_total_spend() -> pl.Expr:
    return (
        pl.col("gross_sales")
        .cum_sum()
        .over("customer_id", order_by="event_timestamp")
        .alias("customer_total_spend")
    )


def feature_customer_mean_event_value() -> pl.Expr:
    return (pl.col("customer_total_spend") / pl.col("history_event_count")).alias("customer_mean_event_value")


def feature_customer_mean_basket_size() -> pl.Expr:
    return (pl.col("_item_count") / pl.col("history_event_count")).alias("customer_mean_basket_size")


def feature_customer_unique_skus() -> pl.Expr:
    return (
        pl.col("_new_products")
        .fill_null(0)
        .cum_sum()
        .over("customer_id", order_by="event_timestamp")
        .alias("customer_unique_skus")
    )


def feature_customer_repeat_ratio() -> pl.Expr:
    return (1 - pl.col("customer_unique_skus") / pl.col("_item_count")).alias("customer_repeat_ratio")


def feature_customer_mean_gap_days() -> pl.Expr:
    # On a checkout timeline, consecutive gaps sum to the tenure
    return (
        pl.when(pl.col("history_event_count") >= 2)
        .then(pl.col("customer_tenure_days") / (pl.col("history_event_count") - 1))
        .alias("customer_mean_gap_days")
    )


def feature_customer_median_gap_days() -> pl.Expr:
    return (
        pl.col("_gap_days")
        .cumulative_eval(pl.element().median())
        .over("customer_id", order_by="event_timestamp")
        .alias("customer_median_gap_days")
    )


def feature_cadence_available() -> pl.Expr:
    return pl.col("_previous").is_not_null().alias("cadence_available")


CUSTOMER_CLUSTER_LOG_FEATURES = (
    "history_event_count",
    "customer_tenure_days",
    "customer_mean_event_value",
    "customer_mean_basket_size",
    "customer_median_gap_days",
)
CUSTOMER_CLUSTER_INPUTS = (*CUSTOMER_CLUSTER_LOG_FEATURES, "customer_repeat_ratio")


def feature_customer_type_clustering(
    features_history_df: pl.DataFrame,
    model: ClusterTransform,
    *,
    timestamp: str,
) -> list[pl.Series]:
    # using kmeans to cluster the customers into k=5 types 
    values = customer_matrix(features_history_df, model.feature_order, model.log1p_features)
    eligible = (features_history_df[timestamp] >= model.fitted_until).to_numpy() & np.isfinite(values[:, 0])
    return model.transform(values, eligible, "customer_type_cluster")


def _rolling_customer_inputs(events_df: pl.DataFrame, window_days: int) -> pl.DataFrame:
    return (
        events_df.sort("customer_id", "event_timestamp")
        .rolling("event_timestamp", period=f"{window_days}d", group_by="customer_id", closed="both")
        .agg(
            pl.len().alias("history_event_count"),
            elapsed_days(pl.col("event_timestamp").max() - pl.col("event_timestamp").min()).alias(
                "customer_tenure_days"
            ),
            pl.col("gross_sales").mean().alias("customer_mean_event_value"),
            pl.col("event_size").mean().alias("customer_mean_basket_size"),
            elapsed_days(pl.col("event_timestamp").diff()).median().alias("customer_median_gap_days"),
            (1 - pl.col("product_ids").explode().n_unique() / pl.col("event_size").sum()).alias(
                "customer_repeat_ratio"
            ),
        )
    )


def calculate_customer_features(
    events_df: pl.DataFrame,
    items_df: pl.DataFrame,
    as_of: datetime | None = None,
    *,
    cluster_model: ClusterTransform | None = None,
    cluster_window_days: int = 90,
) -> pl.DataFrame:
    """Calculates customer features through a cutoff or at every observed checkout."""
    if as_of is not None:
        events_df = events_df.filter(pl.col("event_timestamp") <= as_of)
        items_df = items_df.filter(pl.col("event_timestamp") <= as_of)

    new_products_df = (
        items_df.group_by("customer_id", "product_id")
        .agg(pl.col("event_timestamp").min())
        .group_by(EVENT_KEY)
        .len()
        .rename({"len": "_new_products"})
    )
    history_df = (
        events_df.join(new_products_df, on=EVENT_KEY, how="left", validate="1:1")
        .sort("customer_id", "event_timestamp")
        .with_columns(
            pl.col("event_timestamp").first().over("customer_id").alias("first_event"),
            pl.col("event_timestamp").shift().over("customer_id").alias("_previous"),
            pl.col("event_size").cum_sum().over("customer_id").alias("_item_count"),
            feature_history_event_count(),
            feature_customer_total_spend(),
            feature_customer_unique_skus(),
        )
        .with_columns(
            elapsed_days(pl.col("event_timestamp") - pl.col("_previous")).alias("_gap_days"),
            feature_customer_tenure_days(),
            feature_customer_mean_event_value(),
            feature_customer_mean_basket_size(),
            feature_customer_repeat_ratio(),
            feature_cadence_available(),
        )
        .with_columns(feature_customer_mean_gap_days(), feature_customer_median_gap_days())
    )
    if as_of is None:
        if cluster_model is not None:
            cluster_inputs_df = history_df.select(*EVENT_KEY).join(
                _rolling_customer_inputs(events_df, cluster_window_days),
                on=EVENT_KEY,
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            history_df = history_df.with_columns(
                *feature_customer_type_clustering(cluster_inputs_df, cluster_model, timestamp="event_timestamp"),
            )
        return history_df.select(
            *EVENT_KEY,
            *CUSTOMER_FEATURES,
            pl.selectors.starts_with("customer_type_cluster_distance_"),
            (pl.col("event_timestamp") - pl.col("_previous")).dt.total_seconds().alias("prior_gap_seconds"),
        )
    snapshot_df = (
        history_df.unique("customer_id", keep="last")
        .select(
            "customer_id",
            "first_event",
            pl.col("event_timestamp").alias("last_event"),
            *CUSTOMER_FEATURES,
            pl.col("history_event_count").alias("historical_events"),
            pl.col("customer_total_spend").alias("gross_sales"),
            pl.col("customer_mean_basket_size").alias("mean_basket_size"),
            pl.col("customer_unique_skus").alias("distinct_products"),
            (pl.lit(as_of) - pl.col("event_timestamp")).dt.total_seconds().alias("recency_seconds"),
        )
        .sort("customer_id")
    )
    if cluster_model is not None:
        start = as_of - timedelta(days=cluster_window_days)
        window_df = calculate_customer_features(
            events_df.filter(pl.col("event_timestamp") >= start),
            items_df.filter(pl.col("event_timestamp") >= start),
            as_of,
        )
        cluster_inputs_df = (
            snapshot_df.select("customer_id")
            .join(
                window_df.select("customer_id", *cluster_model.feature_order),
                on="customer_id",
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            .with_columns(pl.lit(as_of).alias("_cutoff"))
        )
        snapshot_df = snapshot_df.with_columns(
            *feature_customer_type_clustering(cluster_inputs_df, cluster_model, timestamp="_cutoff"),
        )
    return snapshot_df


def customer_anchor_features(
    events_df: pl.DataFrame,
    contexts_df: pl.DataFrame,
    *,
    cluster_model: ClusterTransform | None = None,
    cluster_window_days: int = 90,
) -> pl.DataFrame:
    items_df = events_df.select(*EVENT_KEY, pl.col("product_ids").alias("product_id")).explode("product_id")
    history_df = calculate_customer_features(
        events_df,
        items_df,
        cluster_model=cluster_model,
        cluster_window_days=cluster_window_days,
    )
    anchor_df = contexts_df.select("customer_id", "anchor_timestamp").join(
        history_df.select(
            "customer_id",
            pl.col("event_timestamp").alias("anchor_timestamp"),
            *CUSTOMER_FEATURES,
            pl.col("history_event_count").alias("historical_events"),
            pl.col("customer_total_spend").alias("gross_sales_to_anchor"),
            pl.col("customer_mean_basket_size").alias("mean_basket_size"),
            "prior_gap_seconds",
            pl.selectors.starts_with("customer_type_cluster_distance_"),
        ),
        on=["customer_id", "anchor_timestamp"],
        how="inner",
        validate="1:1",
        maintain_order="left",
    )
    return calculate_temporal_features(anchor_df)


customer_features = calculate_customer_features
