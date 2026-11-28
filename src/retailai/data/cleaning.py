from dataclasses import dataclass

import polars as pl

from retailai.contracts import BUSINESS_COLUMNS, ID_COLUMNS, RAW_SCHEMA
from retailai.data.invoices import invoice_times

KEY_COLUMNS = (*ID_COLUMNS, "invoice_timestamp")
SOURCE_KEY = ("source_sheet", "source_row")
MERCHANDISE_PATTERN = r"^[0-9]{5}[A-Z]{0,3}$"
MERCHANDISE_EXCEPTIONS = ("PADS", "SP1002")


@dataclass(frozen=True)
class CleanedTransactions:
    transactions: pl.DataFrame
    rejected: pl.DataFrame
    audit: dict[str, object]


def remove_sheet_overlap(transactions_df: pl.DataFrame) -> pl.DataFrame:
    # Match copies by occurrence within each sheet, retaining the larger multiplicity.
    return (
        transactions_df.sort(*SOURCE_KEY)
        .with_columns(pl.col("source_row").cum_count().over(*BUSINESS_COLUMNS, "source_sheet").alias("_copy"))
        .unique([*BUSINESS_COLUMNS, "_copy"], keep="first")
        .drop("_copy")
    )


def clean_transactions(raw_df: pl.DataFrame, parse_rejects_df: pl.DataFrame) -> CleanedTransactions:
    if raw_df.schema != RAW_SCHEMA:
        raise ValueError("Unexpected raw transaction schema")
    missing = {column: raw_df[column].null_count() for column in BUSINESS_COLUMNS}
    raw_cancellations = raw_df.select(
        pl.col("invoice_id").str.starts_with("C").fill_null(False).sum().alias("cancellations"),
        (pl.col("quantity") < 0).fill_null(False).sum().alias("negative_quantities"),
        (pl.col("invoice_id").str.starts_with("C").fill_null(False) | (pl.col("quantity") < 0).fill_null(False))
        .sum()
        .alias("return_or_cancel"),
    ).row(0, named=True)
    raw_duplicate_groups = (
        raw_df.group_by(BUSINESS_COLUMNS)
        .agg(pl.col("source_sheet").n_unique().alias("sheets"))
        .filter(pl.col("sheets") > 1)
        .height
    )
    transactions_df = raw_df.join(parse_rejects_df.select(*SOURCE_KEY), on=SOURCE_KEY, how="anti")
    rejected_frames = [
        parse_rejects_df.select(*SOURCE_KEY, "reasons").explode("reasons").rename({"reasons": "reason"})
    ]
    removed = {"parse_rejected_rows": raw_df.height - transactions_df.height}
    rules = (
        ("missing_required_field", pl.any_horizontal(pl.col(KEY_COLUMNS).is_null())),
        (
            "cancellation_or_negative_quantity",
            pl.col("invoice_id").str.starts_with("C") | (pl.col("quantity") < 0),
        ),
        ("nonpositive_or_missing_quantity", pl.col("quantity").is_null() | (pl.col("quantity") <= 0)),
        ("invalid_price", (~pl.col("unit_price").is_finite() | (pl.col("unit_price") <= 0)).fill_null(True)),
        (
            "non_merchandise",
            ~(
                pl.col("product_id").str.contains(MERCHANDISE_PATTERN)
                | pl.col("product_id").is_in(MERCHANDISE_EXCEPTIONS)
            ),
        ),
    )
    for reason, invalid in rules:
        invalid = invalid.fill_null(False)
        rejected_df = transactions_df.filter(invalid).select(*SOURCE_KEY, pl.lit(reason).alias("reason"))
        rejected_frames.append(rejected_df)
        removed[reason] = rejected_df.height
        transactions_df = transactions_df.filter(~invalid)

    legacy_dedup_rows = transactions_df.unique(BUSINESS_COLUMNS).height
    dedup_df = remove_sheet_overlap(transactions_df)
    dropped_copies_df = transactions_df.join(dedup_df.select(*SOURCE_KEY), on=SOURCE_KEY, how="anti")
    removed["cross_sheet_duplicate"] = dropped_copies_df.height
    rejected_frames.append(dropped_copies_df.select(*SOURCE_KEY, pl.lit("cross_sheet_duplicate").alias("reason")))

    invoice_times_df = invoice_times(dedup_df)
    checked_df = dedup_df.join(
        invoice_times_df.select("invoice_id", "invoice_completed_at", "invalid_invoice"),
        on="invoice_id",
        validate="m:1",
    )
    quarantined_df = checked_df.filter(pl.col("invalid_invoice"))
    removed["inconsistent_invoice"] = quarantined_df.height
    rejected_frames.append(quarantined_df.select(*SOURCE_KEY, pl.lit("inconsistent_invoice").alias("reason")))
    clean_df = (
        checked_df.filter(~pl.col("invalid_invoice"))
        .drop("invalid_invoice")
        .with_columns((pl.col("unit_price") * pl.col("quantity")).alias("line_sales"))
        .sort("invoice_completed_at", "invoice_id", *SOURCE_KEY)
    )
    audit: dict[str, object] = {
        "raw_rows": raw_df.height,
        "missing_by_field": missing,
        **raw_cancellations,
        "cross_sheet_exact_groups_raw": raw_duplicate_groups,
        "removed_by_reason": removed,
        "cleaned_rows": clean_df.height,
        "within_sheet_repeats_preserved_before_invoice_validation": dedup_df.height - legacy_dedup_rows,
        "short_span_invoices_retained": invoice_times_df.filter(
            ~pl.col("invalid_invoice") & (pl.col("span_us") > 0)
        ).height,
        "quarantined_invoices": invoice_times_df["invalid_invoice"].sum(),
        "valid_invoices": clean_df["invoice_id"].n_unique(),
        "customers": clean_df["customer_id"].n_unique(),
        "products": clean_df["product_id"].n_unique(),
    }
    if sum(removed.values()) + clean_df.height != raw_df.height:
        raise RuntimeError("Cleaning counts do not reconcile")
    return CleanedTransactions(clean_df, pl.concat(rejected_frames).sort(*SOURCE_KEY, "reason"), audit)
