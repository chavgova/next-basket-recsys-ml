from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from retailai.artifacts.manifest import ARTIFACT_SCHEMA_VERSION, sha256, write_json, write_parquet
from retailai.config import Settings
from retailai.contracts import SOURCE_ARCHIVE, SOURCE_PAGE, TIMESTAMP_CONVENTION, WORKBOOK_COLUMNS, WORKSHEETS
from retailai.data.validation import standardize_sheet


@dataclass(frozen=True)
class IngestedWorkbook:
    transactions: pl.DataFrame
    rejected: pl.DataFrame
    manifest: dict[str, object]


def read_workbook(path: Path) -> IngestedWorkbook:
    workbook_checksum = sha256(path)
    sheets = pl.read_excel(
        path,
        sheet_id=0,
        engine="calamine",
        drop_empty_rows=False,
        schema_overrides=dict.fromkeys(WORKBOOK_COLUMNS, pl.String),
    )
    if set(sheets) != set(WORKSHEETS):
        raise ValueError(f"Unexpected workbook worksheets: {list(sheets)}")

    validated = [standardize_sheet(sheets.pop(sheet), sheet) for sheet in WORKSHEETS]
    transactions_df = pl.concat([sheet.transactions for sheet in validated])
    rejected_df = pl.concat([sheet.rejected for sheet in validated])

    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "source_url": SOURCE_PAGE,
        "download_url": SOURCE_ARCHIVE,
        "workbook": path.name,
        "workbook_sha256": workbook_checksum,
        "timestamp_convention": TIMESTAMP_CONVENTION,
        "ingested_at": datetime.now(UTC).isoformat(),
        "raw_rows": transactions_df.height,
        "parse_reject_rows": rejected_df.height,
        "worksheets": {
            name: {"rows": sheet.transactions.height, "parse_reject_rows": sheet.rejected.height}
            for name, sheet in zip(WORKSHEETS, validated, strict=True)
        },
        "schema": {name: str(dtype) for name, dtype in transactions_df.schema.items()},
    }
    return IngestedWorkbook(transactions_df, rejected_df, manifest)


def ingest(settings: Settings, output_dir: Path) -> IngestedWorkbook:
    workbook = settings.paths.workbook

    if not workbook.is_file():
        raise FileNotFoundError(f"Workbook not found. Add the Excel workbook at: {workbook}")

    ingested = read_workbook(workbook)
    write_parquet(output_dir / "transactions_raw.parquet", ingested.transactions)
    write_parquet(output_dir / "parse_rejects.parquet", ingested.rejected)
    write_json(output_dir / "ingestion.json", ingested.manifest)
    return ingested
