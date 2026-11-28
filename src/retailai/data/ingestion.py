import logging
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import polars as pl

from retailai.artifacts.manifest import ARTIFACT_SCHEMA_VERSION, atomic_output, sha256, write_json, write_parquet
from retailai.config import Settings
from retailai.contracts import SOURCE_ARCHIVE, SOURCE_PAGE, TIMESTAMP_CONVENTION, WORKBOOK_COLUMNS, WORKSHEETS
from retailai.data.validation import standardize_sheet

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestedWorkbook:
    transactions: pl.DataFrame
    rejected: pl.DataFrame
    manifest: dict[str, object]


def download_workbook(path: Path, *, timeout: float, attempts: int) -> None:
    if path.exists():
        return

    with TemporaryDirectory(prefix="retailai-download-") as scratch:
        archive_path = Path(scratch) / "workbook.zip"
        for attempt in range(1, attempts + 1):
            try:
                with urlopen(SOURCE_ARCHIVE, timeout=timeout) as response, archive_path.open("wb") as out:
                    shutil.copyfileobj(response, out)

                with ZipFile(archive_path) as archive:
                    matches = [
                        entry for entry in archive.namelist() if Path(entry).name == "online_retail_II.xlsx"
                    ]
                    if len(matches) != 1:
                        raise ValueError("The UCI archive must contain exactly one Online Retail II workbook")

                    with archive.open(matches[0]) as workbook, atomic_output(path) as temporary_path:
                        with temporary_path.open("wb") as out:
                            shutil.copyfileobj(workbook, out)
                        with ZipFile(temporary_path) as xlsx:
                            xlsx.getinfo("xl/workbook.xml")
                return

            except (URLError, TimeoutError, BadZipFile) as error:
                retryable = not isinstance(error, HTTPError) or error.code == 429 or error.code >= 500
                if not retryable or attempt == attempts:
                    raise
                LOGGER.warning("Workbook download attempt %d failed: %s", attempt, error)
                sleep(min(2 ** (attempt - 1), 8))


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


def ingest(settings: Settings, output_dir: Path, *, offline: bool = False) -> IngestedWorkbook:
    workbook = settings.paths.workbook

    if not workbook.is_file():
        if offline:
            raise FileNotFoundError(f"Workbook unavailable in offline mode: {workbook}")
        download_workbook(
            workbook,
            timeout=settings.run.download_timeout_seconds,
            attempts=settings.run.download_attempts,
        )

    ingested = read_workbook(workbook)
    write_parquet(output_dir / "transactions_raw.parquet", ingested.transactions)
    write_parquet(output_dir / "parse_rejects.parquet", ingested.rejected)
    write_json(output_dir / "ingestion.json", ingested.manifest)
    return ingested
