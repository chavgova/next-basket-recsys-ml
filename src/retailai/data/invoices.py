import polars as pl

MAX_INVOICE_SPAN_SECONDS = 120


def invoice_times(transactions_df: pl.DataFrame) -> pl.DataFrame:
    return (
        transactions_df.group_by("invoice_id")
        .agg(
            pl.col("customer_id").n_unique().alias("customers"),
            pl.col("invoice_timestamp").min().alias("first_line"),
            pl.col("invoice_timestamp").max().alias("invoice_completed_at"),
            pl.len().alias("lines"),
        )
        .with_columns(
            (pl.col("invoice_completed_at") - pl.col("first_line")).dt.total_microseconds().alias("span_us")
        )
        .with_columns(
            ((pl.col("customers") > 1) | (pl.col("span_us") > MAX_INVOICE_SPAN_SECONDS * 1_000_000)).alias(
                "invalid_invoice"
            )
        )
    )


def build_invoice_items(clean_df: pl.DataFrame) -> pl.DataFrame:
    return (
        clean_df.group_by("customer_id", "invoice_id", "invoice_completed_at", "product_id")
        .agg(
            pl.col("quantity").sum().alias("units"),
            pl.col("line_sales").sum().alias("gross_sales"),
            pl.len().alias("purchase_lines"),
        )
        .sort("customer_id", "invoice_completed_at", "invoice_id", "product_id")
    )


def build_invoices(invoice_items_df: pl.DataFrame) -> pl.DataFrame:
    return (
        invoice_items_df.group_by("customer_id", "invoice_id", "invoice_completed_at")
        .agg(
            pl.col("product_id").sort().alias("product_ids"),
            pl.len().alias("invoice_size"),
            pl.col("units").sum(),
            pl.col("gross_sales").sum(),
            pl.col("purchase_lines").sum(),
        )
        .sort("customer_id", "invoice_completed_at", "invoice_id")
    )
