from dataclasses import asdict

import polars as pl

from retailai.candidates.generation import baseline_candidate_products
from retailai.config import CandidateSettings, Temporal
from retailai.contracts import Split
from retailai.data.contexts import target_split
from retailai.evaluation.metrics import ranking_metrics
from retailai.models.baselines import Baseline
from retailai.serving.predictor import Predictor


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


def evaluate_baselines(
    events_df: pl.DataFrame, contexts_df: pl.DataFrame, settings: CandidateSettings, *, unlock_test: bool = False
) -> dict[str, object]:
    split = Split.TEST if unlock_test else Split.VALIDATION

    contexts_df = contexts_df.filter((pl.col("target_split") == split.value) & pl.col("deployment_eligible"))

    if contexts_df.is_empty():
        return {"split": split.value, "contexts": 0, "customers": 0, "metrics": [], "candidate_coverage": None}
    predictor = Predictor.from_events(events_df, settings)
    metric_rows = []
    candidate_rows = []

    for customer_id, anchor, target_products in contexts_df.select(
        "customer_id", "anchor_timestamp", "target_product_ids"
    ).iter_rows():
        actual = set(target_products)
        history = predictor.index.history(customer_id, anchor)
        popularity = predictor.index.popularity(anchor)
        pool = baseline_candidate_products(history, popularity)
        hits = pool & actual
        previously_purchased = set(history.frequencies)
        repeat = actual & previously_purchased
        discovery = actual - repeat
        candidate_rows.append(
            (
                len(pool),
                len(actual),
                len(hits),
                len(repeat),
                len(hits & repeat),
                len(discovery),
                len(hits & discovery),
                sum(predictor.index.known_product(product_id, anchor) for product_id in actual),
            )
        )

        for rule in Baseline:
            ranked = predictor.rank(rule, history, popularity, max(settings.top_k))
            for k in settings.top_k:
                scores = ranking_metrics(ranked, actual, previously_purchased, k)
                metric_rows.append({"rule": rule.value, "k": k, **asdict(scores)})

    scores_df = pl.DataFrame(metric_rows)
    metrics = (
        scores_df.group_by("rule", "k")
        .agg(pl.len().alias("contexts"), pl.exclude("rule", "k").mean())
        .sort("k", "ndcg", "rule", descending=[False, True, False])
        .to_dicts()
    )
    sizes, total, found, total_repeat, found_repeat, total_discovery, found_discovery, known = zip(
        *candidate_rows, strict=True
    )

    return {
        "split": split.value,
        "contexts": contexts_df.height,
        "customers": contexts_df["customer_id"].n_unique(),
        "candidate_settings": settings.model_dump(
            mode="json",
            include={"popularity_window_days", "popularity_limit", "top_k"},
        ),
        "candidate_coverage": {
            "positive_labels": sum(total),
            "found_positive_labels": sum(found),
            "recall": sum(found) / sum(total),
            "repeat_recall": sum(found_repeat) / sum(total_repeat) if sum(total_repeat) else None,
            "discovery_recall": sum(found_discovery) / sum(total_discovery) if sum(total_discovery) else None,
            "anchor_catalog_recall_ceiling": sum(known) / sum(total),
            "median_pool_size": pl.Series(sizes).median(),
            "candidate_pairs": sum(sizes),
        },
        "metrics": metrics,
    }
