from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from retailai.artifacts.manifest import read_json, write_json, write_parquet
from retailai.candidates.generation import generate_candidates
from retailai.config import Settings
from retailai.contracts import TIMESTAMP_DTYPE, Split
from retailai.data.pipeline import resolve_run
from retailai.features.clustering import FeatureClusters
from retailai.features.customer import CUSTOMER_FEATURES, customer_anchor_features
from retailai.features.history import EventIndex
from retailai.features.interaction import attach_interaction_features, build_interaction_history
from retailai.features.minilm import MiniLM
from retailai.features.product import calculate_product_features, product_categories

CONTEXT_KEY = ("customer_id", "anchor_timestamp")
EXAMPLE_KEY = (*CONTEXT_KEY, "product_id")
PRODUCT_COLUMNS = (
    "product_event_count",
    "product_event_count_90d",
    "product_unique_customers",
    "product_age_days",
    "product_last_price",
)


def record_retrieval(
    totals: Counter[str],
    pool: set[str],
    target: set[str],
    seen: set[str],
) -> None:
    repeat = target & seen
    discovery = target - seen
    totals.update(
        {
            "contexts": 1,
            "candidates": len(pool),
            "unseen_candidates": len(pool - seen),
            "target_items": len(target),
            "retrieved_target_items": len(pool & target),
            "repeat_items": len(repeat),
            "retrieved_repeat_items": len(pool & repeat),
            "discovery_items": len(discovery),
            "retrieved_discovery_items": len(pool & discovery),
            "contexts_without_hits": int(not pool & target),
        }
    )


def build_day_pairs(
    contexts_df: pl.DataFrame,
    index: EventIndex,
    category_by_sku: dict[str, int],
    settings: Settings,
    split: Split,
    rng: np.random.Generator,
    audit: Counter[str],
    negatives_per_positive: int,
) -> pl.DataFrame:
    # customer-product pairs per day
    rows: list[tuple[str, datetime, str, int]] = []
    for customer_id, anchor, target_ids in contexts_df.select(*CONTEXT_KEY, "target_product_ids").iter_rows():
        pool = generate_candidates(index, customer_id, anchor, category_by_sku, settings.candidates)
        target = set(target_ids)
        record_retrieval(audit, pool.products, target, pool.seen)

        positives = sorted(pool.products & target)
        negatives = sorted(pool.products - target)

        if split == Split.TRAIN:
            if not positives:
                continue
            limit = negatives_per_positive * len(positives)

            if len(negatives) > limit:
                # More weight for popular negatives
                weights = np.sqrt([1 + pool.recent_counts.get(sku, 0) for sku in negatives])
                chosen = rng.choice(len(negatives), size=limit, replace=False, p=weights / weights.sum())
                negatives = [negatives[i] for i in sorted(chosen)]

        rows.extend((customer_id, anchor, sku, 1) for sku in positives)
        rows.extend((customer_id, anchor, sku, 0) for sku in negatives)

    return pl.DataFrame(
        rows,
        schema={
            "customer_id": pl.String,
            "anchor_timestamp": TIMESTAMP_DTYPE,
            "product_id": pl.String,
            "label": pl.UInt8,
        },
        orient="row",
    )


def summarize_retrieval(totals: Counter[str]) -> dict[str, int | float | None]:
    report: dict[str, int | float | None] = dict(totals)

    for name in ("target", "repeat", "discovery"):
        count = totals[f"{name}_items"]
        report[f"{name}_recall"] = totals[f"retrieved_{name}_items"] / count if count else None

    contexts = totals["contexts"]
    report["mean_candidates"] = totals["candidates"] / contexts if contexts else None
    report["mean_unseen_candidates"] = totals["unseen_candidates"] / contexts if contexts else None
    return report


@dataclass(frozen=True)
class SupervisedInputs:
    event_index: EventIndex
    customer_features: pl.DataFrame
    interaction_history: pl.DataFrame
    items: pl.DataFrame
    lines: pl.DataFrame
    clusters: FeatureClusters | None
    encoder: MiniLM | None


def load_supervised_inputs(
    run: Path,
    settings: Settings,
    contexts_df: pl.DataFrame | None,
    max_anchor: datetime | None,
    cluster_file: str | None,
) -> SupervisedInputs:
    events = pl.scan_parquet(run / "events.parquet")
    items = pl.scan_parquet(run / "event_items.parquet")
    lines = pl.scan_parquet(run / "transactions_clean.parquet")
    if max_anchor is not None:
        events = events.filter(pl.col("event_timestamp") <= max_anchor)
        items = items.filter(pl.col("event_timestamp") <= max_anchor)
        lines = lines.filter(pl.col("invoice_completed_at") <= max_anchor)

    events_df = events.collect()
    items_df = items.select("customer_id", "product_id", "event_timestamp", "units", "gross_sales").collect()
    lines_df = lines.select(
        "product_id", "description", "invoice_completed_at", "invoice_timestamp", "invoice_id", "unit_price"
    ).collect()
    if contexts_df is None:
        contexts_df = events_df.select("customer_id", pl.col("event_timestamp").alias("anchor_timestamp"))

    clusters = encoder = None
    if cluster_file:
        clusters = FeatureClusters.model_validate_json((run / cluster_file).read_text())
        encoder = MiniLM(
            settings.features.minilm_cache_dir or settings.paths.dataset_dir / "minilm",
            offline=True,
            threads=settings.run.polars_threads,
        )

    customer_df = customer_anchor_features(
        events_df,
        contexts_df,
        cluster_model=clusters.customer if clusters else None,
        cluster_window_days=clusters.customer_window_days if clusters else 90,
    ).select(
        *CONTEXT_KEY,
        *CUSTOMER_FEATURES,
        "anchor_month",
        "anchor_weekday",
        "anchor_hour",
        pl.selectors.starts_with("customer_type_cluster_distance_"),
    )
    return SupervisedInputs(
        EventIndex(events_df, window_days=settings.candidates.popularity_window_days),
        customer_df,
        build_interaction_history(events_df, items_df),
        items_df,
        lines_df,
        clusters,
        encoder,
    )


def products_at_day_start(inputs: SupervisedInputs, day: datetime) -> pl.DataFrame:
    return calculate_product_features(
        inputs.items.filter(pl.col("event_timestamp") < day),
        inputs.lines.filter(pl.col("invoice_completed_at") < day),
        day,
        cluster_model=inputs.clusters.product if inputs.clusters else None,
        embed=inputs.encoder,
    )


def enrich_candidate_pairs(
    pairs_df: pl.DataFrame, inputs: SupervisedInputs, products_df: pl.DataFrame
) -> pl.DataFrame:
    enriched_df = pairs_df.join(inputs.customer_features, on=CONTEXT_KEY, how="left", validate="m:1").join(
        products_df.select(
            "product_id",
            *PRODUCT_COLUMNS,
            pl.selectors.starts_with("product_semantic_cluster_distance_"),
        ),
        on="product_id",
        how="left",
        validate="m:1",
    )
    if enriched_df["history_event_count"].null_count():
        raise ValueError("A candidate has no matching customer anchor")
    return attach_interaction_features(enriched_df, inputs.interaction_history)


def build_month_pairs(
    contexts_df: pl.DataFrame,
    inputs: SupervisedInputs,
    settings: Settings,
    split: Split,
    rng: np.random.Generator,
    audit: Counter[str],
    negatives_per_positive: int,
) -> pl.DataFrame | None:
    # first we calculate product features before each day midnight, then combine the finished daily rows
    batches = []
    days = contexts_df.with_columns(pl.col("anchor_timestamp").dt.truncate("1d").alias("_day")).partition_by(
        "_day", as_dict=True
    )
    for (day,), day_contexts_df in sorted(days.items()):
        products_df = products_at_day_start(inputs, day)
        pairs_df = build_day_pairs(
            day_contexts_df,
            inputs.event_index,
            product_categories(products_df),
            settings,
            split,
            rng,
            audit,
            negatives_per_positive,
        )
        if pairs_df.is_empty():
            continue
        if pairs_df.select(pl.struct(*EXAMPLE_KEY).n_unique()).item() != pairs_df.height:
            raise ValueError("Duplicate candidate pairs")

        batches.append(enrich_candidate_pairs(pairs_df, inputs, products_df))

    return pl.concat(batches) if batches else None


def supervised_pair_shards(directory: Path, expected_rows: int) -> list[Path]:
    shards = sorted((directory / "pairs").glob("*.parquet"))
    rows = 0
    if shards:
        # row counts without loading the feature columns
        rows = pl.scan_parquet(shards).select(pl.len()).collect().item()
    if not shards or rows != expected_rows:
        raise ValueError(
            f"Incomplete supervised export at {directory}: expected {expected_rows} pairs, found {rows}"
        )
    return shards


def export_supervised_preprocessed_data(
    settings: Settings,
    split: Split,
    *,
    run_id: str | None = None,
    negatives_per_positive: int = 5,
) -> Path:
    # apply setting and complete target baskets for one split based on the parquets
    if negatives_per_positive < 1:
        raise ValueError("negatives_per_positive must be positive")

    run = resolve_run(settings, run_id)
    cluster_file = read_json(run / "manifest.json").get("feature_clusters")
    parameters = {
        "dataset_run_id": run.name,
        "split": split.value,
        "feature_schema_version": 1,
        "candidate_settings": settings.candidates.model_dump(mode="json"),
        "feature_clusters": cluster_file,
        "product_cutoff": "strictly before anchor-date midnight",
        "seed": settings.run.seed,
        "negatives_per_positive": negatives_per_positive if split == Split.TRAIN else None,
    }
    output_root = settings.paths.artifact_dir / run.name / "supervised"
    output = output_root / split.value

    if output.exists():
        existing = read_json(output / "manifest.json")
        if all(existing.get(key) == value for key, value in parameters.items()):
            supervised_pair_shards(output, existing["rows"])
            return output
        raise FileExistsError(f"Export at {output} uses different settings")

    contexts_df = (
        pl.read_parquet(run / "contexts.parquet")
        .filter((pl.col("target_split") == split.value) & pl.col("deployment_eligible"))
        .sort("anchor_timestamp", "customer_id")
    )
    max_anchor = contexts_df["anchor_timestamp"].max()

    if not isinstance(max_anchor, datetime):
        raise ValueError(f"No deployment-eligible contexts for {split.value}")
    if contexts_df.select(pl.struct(*CONTEXT_KEY).n_unique()).item() != contexts_df.height:
        raise ValueError("Duplicate checkout contexts")

    inputs = load_supervised_inputs(run, settings, contexts_df, max_anchor, cluster_file)
    rng = np.random.default_rng(settings.run.seed)
    audit: Counter[str] = Counter()
    feature_schema = None
    rows = positives = 0

    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_root, prefix=".pending-") as directory:
        # Publish only after every shard and its manifest have been written.
        staging = Path(directory)
        months = contexts_df.with_columns(
            pl.col("anchor_timestamp").dt.truncate("1mo").alias("_month")
        ).partition_by("_month", as_dict=True)
        for (month,), month_contexts_df in sorted(months.items()):
            batch_df = build_month_pairs(
                month_contexts_df, inputs, settings, split, rng, audit, negatives_per_positive
            )
            if batch_df is None:
                continue
            schema = [
                {"name": name, "dtype": str(dtype)}
                for name, dtype in batch_df.schema.items()
                if name not in {*EXAMPLE_KEY, "label"}
            ]
            if feature_schema is not None and schema != feature_schema:
                raise ValueError("Feature schema changed between shards")
            feature_schema = schema
            rows += batch_df.height
            positives += int(batch_df["label"].sum())
            write_parquet(staging / "pairs" / f"{month:%Y-%m}.parquet", batch_df)

        if not rows or (split == Split.TRAIN and positives in (0, rows)):
            raise ValueError(f"{split.value} has insufficient labeled candidate rows")

        write_parquet(staging / "contexts.parquet", contexts_df)
        write_json(
            staging / "manifest.json",
            {
                **parameters,
                "feature_schema": feature_schema,
                "rows": rows,
                "positive_rows": positives,
                "retrieval": summarize_retrieval(audit),
            },
        )
        staging.rename(output)
    return output


def build_prediction_pairs(
    inputs: SupervisedInputs,
    settings: Settings,
    customer_id: str,
    anchor: datetime,
) -> pl.DataFrame:
    day = anchor.replace(hour=0, minute=0, second=0, microsecond=0)
    products_df = products_at_day_start(inputs, day)
    pool = generate_candidates(
        inputs.event_index,
        customer_id,
        anchor,
        product_categories(products_df),
        settings.candidates,
    )
    pairs_df = pl.DataFrame(
        [(customer_id, anchor, sku) for sku in sorted(pool.products)],
        schema={
            "customer_id": pl.String,
            "anchor_timestamp": TIMESTAMP_DTYPE,
            "product_id": pl.String,
        },
        orient="row",
    )

    if pairs_df.is_empty():
        return pairs_df

    return enrich_candidate_pairs(pairs_df, inputs, products_df)
