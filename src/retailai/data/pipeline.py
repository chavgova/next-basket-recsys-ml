import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import polars as pl

from retailai.artifacts.manifest import ARTIFACT_SCHEMA_VERSION, read_json, write_json, write_parquet
from retailai.config import Settings
from retailai.contracts import Split
from retailai.data.cleaning import clean_transactions
from retailai.data.contexts import build_contexts, feature_reference_end
from retailai.data.events import build_events
from retailai.data.ingestion import ingest
from retailai.data.invoices import build_invoice_items, build_invoices
from retailai.evaluation.reporting import describe_contexts
from retailai.features.customer import customer_anchor_features
from retailai.features.minilm import MiniLM
from retailai.features.pipeline import feature_snapshot, fit_feature_clusters

LOGGER = logging.getLogger(__name__)


def resolve_run(settings: Settings, run_id: str | None = None) -> Path:
    if run_id is None:
        run_id = read_json(settings.paths.dataset_dir / "current.json").get("run_id")
    if not isinstance(run_id, str) or re.fullmatch(r"[0-9a-f]{32}", run_id) is None:
        raise ValueError("Invalid dataset run identifier")
    path = settings.paths.dataset_dir / "runs" / run_id
    manifest = read_json(path / "manifest.json")
    if manifest.get("schema_version") != ARTIFACT_SCHEMA_VERSION or manifest.get("run_id") != run_id:
        raise ValueError(f"Unsupported or invalid dataset manifest: {path}")
    if manifest.get("temporal") != settings.temporal.model_dump(mode="json"):
        raise ValueError("Dataset run uses different temporal settings; prepare it with the active config")
    return path


def smoke_sample(raw_df: pl.DataFrame, *, customers: int, seed: int) -> pl.DataFrame:
    selected_df = (
        raw_df.select("customer_id")
        .drop_nulls()
        .unique()
        .with_columns(pl.col("customer_id").hash(seed=seed).alias("_order"))
        .sort("_order", "customer_id")
        .head(customers)
        .select("customer_id")
    )
    return raw_df.join(selected_df, on="customer_id", how="semi")


def prepare(settings: Settings, *, offline: bool = False) -> Path:
    root = settings.paths.dataset_dir
    runs_dir = root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    output_dir = runs_dir / run_id

    with TemporaryDirectory(dir=runs_dir, prefix=".pending-") as temporary:
        staging_dir = Path(temporary)
        workbook = ingest(settings, staging_dir, offline=offline)
        LOGGER.info("Cleaning %d transaction lines", workbook.transactions.height)
        cleaned = clean_transactions(workbook.transactions, workbook.rejected)
        clean_df = cleaned.transactions

        if settings.run.mode == "smoke":
            clean_df = smoke_sample(clean_df, customers=settings.run.smoke_customers, seed=settings.run.seed)

        invoice_items_df = build_invoice_items(clean_df)
        invoices_df = build_invoices(invoice_items_df)
        events_df, event_items_df = build_events(invoices_df, invoice_items_df)
        contexts_df = build_contexts(events_df, settings.temporal)
        reference_end = feature_reference_end(events_df, settings.temporal)
        clusters = None
        embed = None
        if settings.features.clustering_enabled:
            embed = MiniLM(
                settings.features.minilm_cache_dir or root / "minilm",
                offline=offline,
                threads=settings.run.polars_threads,
            )
            clusters = fit_feature_clusters(events_df, event_items_df, clean_df, reference_end, settings, embed)
            write_json(staging_dir / "feature_clusters.json", clusters.model_dump(mode="json"))
        snapshots = feature_snapshot(
            events_df, event_items_df, clean_df, reference_end, clusters=clusters, embed=embed
        )
        snapshots["customer_anchor_features"] = customer_anchor_features(
            events_df,
            contexts_df.filter(pl.col("target_split") != Split.TEST.value),
            cluster_model=clusters.customer if clusters else None,
            cluster_window_days=settings.temporal.feature_reference_days,
        )
        frames = {
            "transactions_clean": clean_df,
            "cleaning_rejects": cleaned.rejected,
            "invoice_items": invoice_items_df,
            "invoices": invoices_df,
            "event_items": event_items_df,
            "events": events_df,
            "contexts": contexts_df,
            **snapshots,
        }

        for name, frame in frames.items():
            write_parquet(staging_dir / f"{name}.parquet", frame)

        structure = describe_contexts(events_df, event_items_df, contexts_df, settings.temporal)
        structure.update(
            {
                "median_invoice_size": invoices_df["invoice_size"].median(),
                "max_invoice_size": invoices_df["invoice_size"].max(),
            }
        )

        write_json(staging_dir / "cleaning.json", {**cleaned.audit, "prepared_cleaned_rows": clean_df.height})
        write_json(staging_dir / "structure.json", structure)
        write_json(
            staging_dir / "manifest.json",
            {
                "schema_version": ARTIFACT_SCHEMA_VERSION,
                "run_id": run_id,
                "created_at": datetime.now(UTC).isoformat(),
                "workbook_sha256": workbook.manifest["workbook_sha256"],
                "mode": settings.run.mode,
                "seed": settings.run.seed,
                "temporal": settings.temporal.model_dump(mode="json"),
                "feature_reference_end_exclusive": reference_end.isoformat(),
                "feature_clusters": "feature_clusters.json" if clusters else None,
                "files": {f"{name}.parquet": frame.height for name, frame in frames.items()},
            },
        )
        staging_dir.replace(output_dir)

    write_json(root / "current.json", {"run_id": run_id})
    LOGGER.info("Published dataset run %s", run_id)
    return output_dir
