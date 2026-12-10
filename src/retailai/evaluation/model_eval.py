from collections.abc import Collection, Set
from pathlib import Path
from statistics import fmean

import polars as pl

from retailai.artifacts.manifest import read_json, write_json
from retailai.config import Settings
from retailai.contracts import Split
from retailai.data.pipeline import resolve_run
from retailai.data.supervised import CONTEXT_KEY
from retailai.models.xgboost_model import load_xgboost, score_candidates


def _hits_at_k(predicted_products: Collection[str], target_products: Set[str], k: int) -> int:
    if k < 1:
        raise ValueError("k must be positive")
    if not target_products:
        raise ValueError("target basket must contain at least one product")
    predicted = set(predicted_products)

    if len(predicted) > k:
        raise ValueError("predicted basket exceeds k distinct products")

    return len(predicted.intersection(target_products))


def precision_at_k(predicted_products: Collection[str], target_products: Set[str], k: int) -> float:
    # % of the K recommendation slots that hit the next basket
    return _hits_at_k(predicted_products, target_products, k) / k


def recall_at_k(predicted_products: Collection[str], target_products: Set[str], k: int) -> float:
    # % of distinct next-basket products included in the predicted basket
    return _hits_at_k(predicted_products, target_products, k) / len(target_products)


def hit_rate_at_k(predicted_products: Collection[str], target_products: Set[str], k: int) -> float:
    # % of checkouts with at least one correct prediction
    return float(_hits_at_k(predicted_products, target_products, k) > 0)


def exact_match_at_k(predicted_products: Collection[str], target_products: Set[str], k: int) -> float:
    # % of checkouts where the prediction contained every actual SKU and no extra SKUs
    hits = _hits_at_k(predicted_products, target_products, k)
    return float(hits == len(target_products) == len(set(predicted_products)))


def jaccard_at_k(predicted_products: Collection[str], target_products: Set[str], k: int) -> float:
    # % of distinct SKUs across the predicted and actual baskets that appeared in both
    hits = _hits_at_k(predicted_products, target_products, k)
    return hits / len(set(predicted_products).union(target_products))


def evaluate_model(settings: Settings, bundle: Path, split: Split) -> Path:
    if split not in (Split.VALIDATION, Split.TEST):
        raise ValueError("Model evaluation requires validation or test data")

    manifest = read_json(bundle / "manifest.json")
    run = resolve_run(settings, manifest["dataset_run_id"])
    export_dir = settings.paths.artifact_dir / run.name / "supervised" / split.value
    export = read_json(export_dir / "manifest.json")
    columns = manifest["feature_columns"]
    if (
        export["dataset_run_id"] != run.name
        or export["split"] != split.value
        or export["candidate_settings"] != manifest["candidate_settings"]
        or [field["name"] for field in export["feature_schema"]] != columns
    ):
        raise ValueError("Evaluation export does not match the model bundle")

    model = load_xgboost(bundle, threads=settings.run.polars_threads)
    k = manifest["top_k"]
    predictions = []
    for shard in sorted((export_dir / "pairs").glob("*.parquet")):
        pairs = pl.read_parquet(shard, columns=[*CONTEXT_KEY, "product_id", *columns])
        predictions.append(
            pairs.select(*CONTEXT_KEY, "product_id")
            .with_columns(score_candidates(model, pairs, columns))
            .sort(["score", "product_id"], descending=[True, False])
            .group_by(*CONTEXT_KEY)
            .agg(pl.col("product_id").head(k).alias("predicted_products"))
        )
    if not predictions:
        raise ValueError(f"No candidate shards for {split.value}")

    contexts = pl.read_parquet(export_dir / "contexts.parquet").join(
        pl.concat(predictions), on=CONTEXT_KEY, how="left", validate="1:1"
    )
    baskets = [
        (predicted or [], set(target))
        for predicted, target in contexts.select("predicted_products", "target_product_ids").iter_rows()
    ]
    if not baskets:
        raise ValueError(f"No checkouts to evaluate for {split.value}")

    metrics = (precision_at_k, recall_at_k, hit_rate_at_k, exact_match_at_k, jaccard_at_k)
    report = bundle / f"evaluation_{split.value}.json"
    write_json(
        report,
        {
            "dataset_run_id": run.name,
            "split": split.value,
            "top_k": k,
            "checkouts": len(baskets),
            "metrics": {metric.__name__: fmean(metric(p, t, k) for p, t in baskets) for metric in metrics},
            "candidate_generation": export["retrieval"],
        },
    )
    return report
