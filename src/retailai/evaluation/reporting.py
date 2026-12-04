import polars as pl

from retailai.config import Temporal
from retailai.data.contexts import target_split


def describe_contexts(
    events_df: pl.DataFrame, items_df: pl.DataFrame, contexts_df: pl.DataFrame, temporal: Temporal
) -> dict[str, object]:
    event_summary_df = (
        events_df.with_columns(
            target_split("event_timestamp", temporal).alias("target_split"),
            pl.col("event_timestamp").min().over("customer_id").alias("first_event"),
        )
        .group_by("target_split")
        .agg(
            pl.len().alias("events"),
            pl.col("customer_id").n_unique().alias("customers"),
            (pl.col("event_timestamp") == pl.col("first_event")).sum().alias("first_events"),
        )
        .sort("target_split")
    )

    first_product_df = items_df.group_by("product_id").agg(pl.col("event_timestamp").min().alias("product_debut"))
    first_personal_df = items_df.group_by("customer_id", "product_id").agg(
        pl.col("event_timestamp").min().alias("first_personal_purchase"),
    )

    label_df = (
        contexts_df.select(
            "customer_id",
            "anchor_timestamp",
            "target_split",
            "deployment_eligible",
            pl.col("target_product_ids").alias("product_id"),
        )
        .explode("product_id")
        .join(first_product_df, on="product_id", validate="m:1")
        .join(first_personal_df, on=["customer_id", "product_id"], validate="m:1")
    )
    filters = {
        "original": pl.lit(True),
        "deployment_valid": pl.col("deployment_eligible"),
    }

    populations = {}

    for name, eligible in filters.items():
        context_summary_df = (
            contexts_df.filter(eligible)
            .group_by("target_split")
            .agg(
                pl.len().alias("contexts"),
                pl.col("customer_id").n_unique().alias("customers"),
                (~pl.col("deployment_eligible")).sum().alias("earlier_split_anchors"),
                (pl.col("prior_events") >= 2).sum().alias("with_2plus_prior"),
                pl.col("gap_days").min().alias("gap_min_days"),
                pl.col("gap_days").quantile(0.25, interpolation="linear").alias("gap_p25_days"),
                pl.col("gap_days").median().alias("gap_median_days"),
                pl.col("gap_days").quantile(0.75, interpolation="linear").alias("gap_p75_days"),
                pl.col("gap_days").quantile(0.90, interpolation="linear").alias("gap_p90_days"),
                pl.col("gap_days").max().alias("gap_max_days"),
            )
        )
        target_summary_df = (
            label_df.filter(eligible)
            .group_by("target_split")
            .agg(
                pl.len().alias("target_labels"),
                (pl.col("first_personal_purchase") <= pl.col("anchor_timestamp"))
                .mean()
                .alias("repeat_label_share"),
                (pl.col("product_debut") > pl.col("anchor_timestamp"))
                .mean()
                .alias("anchor_unobserved_label_share"),
                (
                    (pl.col("product_debut") >= pl.col("anchor_timestamp"))
                    & (pl.col("first_personal_purchase") > pl.col("anchor_timestamp"))
                )
                .mean()
                .alias("eda_unobserved_label_share"),
                (pl.col("product_debut") >= temporal.train_cutoff).mean().alias("outside_train_vocab_share"),
            )
        )
        populations[name] = (
            context_summary_df.join(
                target_summary_df,
                on="target_split",
                validate="1:1",
            )
            .sort("target_split")
            .to_dicts()
        )

    return {
        "events": event_summary_df.to_dicts(),
        "shopping_events": events_df.height,
        "shopping_events_with_simultaneous_invoices": events_df.filter(pl.col("invoice_count") > 1).height,
        "eligible_contexts": contexts_df.height,
        "median_gap_days": contexts_df["gap_days"].median(),
        "populations": populations,
    }
