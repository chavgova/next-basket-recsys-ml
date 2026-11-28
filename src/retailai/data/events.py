import polars as pl

from retailai.contracts import EVENT_KEY


def build_events(
    invoices_df: pl.DataFrame,
    invoice_items_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    invoice_groups_df = (
        invoices_df.rename({"invoice_completed_at": "event_timestamp"})
        .group_by(EVENT_KEY)
        .agg(pl.col("invoice_id").sort().alias("invoice_ids"), pl.len().alias("invoice_count"))
    )
    event_items_df = (
        invoice_items_df.rename({"invoice_completed_at": "event_timestamp"})
        .group_by(*EVENT_KEY, "product_id")
        .agg(pl.col("units").sum(), pl.col("gross_sales").sum())
        .sort("event_timestamp", "customer_id", "product_id")
    )
    events_df = (
        event_items_df.group_by(EVENT_KEY)
        .agg(
            pl.col("product_id").sort().alias("product_ids"),
            pl.len().alias("event_size"),
            pl.col("units").sum(),
            pl.col("gross_sales").sum(),
        )
        .join(invoice_groups_df, on=EVENT_KEY, validate="1:1")
        .sort("event_timestamp", "customer_id")
    )
    return events_df, event_items_df
