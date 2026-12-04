from dataclasses import dataclass

import polars as pl

from retailai.contracts import ID_COLUMNS, RAW_SCHEMA, TIMESTAMP_DTYPE, WORKBOOK_COLUMNS


@dataclass(frozen=True)
class ValidatedSheet:
    transactions: pl.DataFrame
    rejected: pl.DataFrame


def normalize_text(column: str) -> pl.Expr:
    normalized = pl.col(column).str.strip_chars().str.replace_all(r"\s+", " ").replace("", None)
    if column in ID_COLUMNS:
        normalized = normalized.str.replace(r"^([0-9]+)\.0+$", "${1}")
    if column in ("invoice_id", "product_id", "description"):
        normalized = normalized.str.to_uppercase()
    return normalized.alias(column)


def standardize_sheet(source_df: pl.DataFrame, sheet: str) -> ValidatedSheet:
    if set(source_df.columns) != set(WORKBOOK_COLUMNS):
        raise ValueError(f"Unexpected worksheet columns in {sheet}: {source_df.columns}")

    transactions_df = (
        source_df.select(pl.col(list(WORKBOOK_COLUMNS)).cast(pl.String))
        .with_row_index("source_row", offset=2)
        .rename(WORKBOOK_COLUMNS)
        .with_columns(pl.lit(sheet).alias("source_sheet"))
        .with_columns(normalize_text(column) for column in WORKBOOK_COLUMNS.values())
        .filter(pl.any_horizontal(pl.col(list(WORKBOOK_COLUMNS.values())).is_not_null()))
    )
    timestamp = pl.col("invoice_timestamp").str.replace("T", " ")
    parsed_df = transactions_df.with_columns(
        timestamp.str.strptime(TIMESTAMP_DTYPE, "%Y-%m-%d %H:%M:%S%.f", strict=False).alias("_timestamp"),
        pl.col("quantity")
        .str.replace(r"^([+-]?[0-9]+)\.0+$", "${1}")
        .cast(pl.Int64, strict=False)
        .alias("_quantity"),
        pl.col("unit_price").cast(pl.Float64, strict=False).alias("_price"),
    )
    invalid_fields = {"invoice_timestamp": "_timestamp", "quantity": "_quantity", "unit_price": "_price"}
    checked_df = parsed_df.with_columns(
        pl.concat_list(
            [
                pl.when(pl.col(source).is_not_null() & pl.col(parsed).is_null()).then(
                    pl.lit(f"unparseable_{source}")
                )
                for source, parsed in invalid_fields.items()
            ]
        )
        .list.drop_nulls()
        .alias("reasons")
    )
    rejected_df = checked_df.filter(pl.col("reasons").list.len() > 0).select(*RAW_SCHEMA.names(), "reasons")
    transactions_df = checked_df.with_columns(
        pl.col("_timestamp").alias("invoice_timestamp"),
        pl.col("_quantity").alias("quantity"),
        pl.col("_price").alias("unit_price"),
    ).select(RAW_SCHEMA.names())

    if transactions_df.schema != RAW_SCHEMA:
        raise TypeError(f"Unexpected standardized schema in {sheet}: {transactions_df.schema}")

    return ValidatedSheet(transactions_df, rejected_df)
