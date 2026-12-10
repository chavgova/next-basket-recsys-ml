from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from zipfile import ZipFile

import polars as pl
import pytest

from retailai.config import Settings
from retailai.contracts import WORKBOOK_COLUMNS
from retailai.data.cleaning import clean_transactions, remove_sheet_overlap
from retailai.data.contexts import build_contexts, feature_reference_end
from retailai.data.events import build_events
from retailai.data.ingestion import download_workbook, ingest, read_workbook
from retailai.data.invoices import build_invoice_items, build_invoices
from retailai.data.validation import standardize_sheet
from retailai.features.pipeline import feature_snapshot


def test_parse_rejects_and_string_ids() -> None:
    source_df = pl.DataFrame(
        [
            ("1.0", "00123a ", " A  NAME ", "2.0", "2011-08-01 12:00:00", "2.5", "0001.0", " UK "),
            ("2", "00012", None, "1.5", "bad", "bad", "0002", "UK"),
            ("3", "00013", None, None, None, None, None, None),
        ],
        schema=list(WORKBOOK_COLUMNS),
        orient="row",
    )
    result = standardize_sheet(source_df, "Year 2009-2010")
    first = result.transactions.row(0, named=True)
    assert (first["invoice_id"], first["product_id"], first["customer_id"]) == ("1", "00123A", "0001")
    assert (first["quantity"], first["description"], first["invoice_timestamp"]) == (
        2,
        "A NAME",
        datetime(2011, 8, 1, 12),
    )
    assert result.rejected["reasons"].to_list() == [
        [
            "unparseable_invoice_timestamp",
            "unparseable_quantity",
            "unparseable_unit_price",
        ]
    ]
    assert result.rejected["source_row"].to_list() == [3]
    with pytest.raises(ValueError, match="worksheet columns"):
        standardize_sheet(source_df.drop("Invoice"), "Invalid")


def test_overlap_preserves_larger_sheet_multiplicity(fixture_workbook: Path) -> None:
    raw_df = read_workbook(fixture_workbook).transactions
    repeated_df = raw_df.filter(pl.col("invoice_id") == "A1")
    assert repeated_df.height == 3
    kept_df = remove_sheet_overlap(repeated_df)
    assert kept_df.height == 2
    assert kept_df["source_sheet"].n_unique() == 1


def test_cleaning_keeps_short_spans_and_reports_invalid_rows() -> None:
    fields = ("Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country")
    timestamp = datetime(2011, 8, 1, 12)
    start = timestamp.isoformat(sep=" ")
    short_end = (timestamp + timedelta(minutes=2)).isoformat(sep=" ")
    long_end = (timestamp + timedelta(minutes=3)).isoformat(sep=" ")
    source_df = pl.DataFrame(
        [
            ("A", "10001", "Regular", "1", start, "2", "1", "UK"),
            ("A", "SP1002", None, "1", short_end, "2", "1", "UK"),
            ("B", "10001", None, "1", start, "2", "1", "UK"),
            ("B", "10001", None, "1", long_end, "2", "1", "UK"),
            ("D", "10001", None, "1", start, "2", "1", "UK"),
            ("D", "10001", None, "1", start, "2", "2", "UK"),
            ("C44", "10001", None, "-1", start, "2", "1", "UK"),
            ("E", "10001", None, "-4", start, "2", "1", "UK"),
            ("F", "10001", None, "0", start, "2", "1", "UK"),
            ("G", "10001", None, "1", start, "NaN", "1", "UK"),
            ("H", "POST", None, "1", start, "2", "1", "UK"),
            ("I", None, None, "1", start, "2", "1", "UK"),
            ("J", "10001", None, "1", start, "2", None, "UK"),
            ("K", "10001", None, "1", None, "2", "1", "UK"),
            ("L", "10001", None, "1", "bad", "2", "1", "UK"),
        ],
        schema=list(fields),
        orient="row",
    )
    sheet = standardize_sheet(source_df, "one")
    result = clean_transactions(sheet.transactions, sheet.rejected)
    assert set(result.transactions["product_id"]) == {"10001", "SP1002"}
    assert result.transactions["invoice_completed_at"].to_list() == [datetime.fromisoformat(short_end)] * 2
    assert result.audit["short_span_invoices_retained"] == 1
    assert result.audit["quarantined_invoices"] == 2
    assert result.audit["removed_by_reason"] == {
        "parse_rejected_rows": 1,
        "missing_required_field": 3,
        "cancellation_or_negative_quantity": 2,
        "nonpositive_or_missing_quantity": 1,
        "invalid_price": 1,
        "non_merchandise": 1,
        "cross_sheet_duplicate": 0,
        "inconsistent_invoice": 4,
    }
    assert result.rejected.height == 13
    with pytest.raises(ValueError, match="schema"):
        clean_transactions(sheet.transactions.drop("invoice_id"), sheet.rejected)


def test_event_grouping_cutoffs_and_historical_snapshot(settings: Settings, fixture_workbook: Path) -> None:
    workbook = read_workbook(fixture_workbook)
    clean_df = clean_transactions(workbook.transactions, workbook.rejected).transactions
    items_df = build_invoice_items(clean_df)
    events_df, event_items_df = build_events(build_invoices(items_df), items_df)
    tied_df = events_df.filter(pl.col("invoice_count") == 2)
    assert tied_df.select("product_ids", "invoice_ids").row(0) == (["10001", "10003"], ["A3", "A4"])
    contexts_df = build_contexts(events_df, settings.temporal)
    contexts = contexts_df.filter(pl.col("customer_id") == "00001")
    assert contexts["target_split"].to_list() == ["train", "validation", "validation", "test", "test"]
    assert contexts["deployment_eligible"].to_list() == [True, False, True, False, True]
    assert (contexts["gap_days"] > 0).all()
    cutoff = feature_reference_end(events_df, settings.temporal)
    assert cutoff == datetime(2011, 3, 1)
    snapshots = feature_snapshot(events_df, event_items_df, clean_df, cutoff)
    assert snapshots["product_features"].select("product_id", "canonical_description").row(0) == (
        "10001",
        "OLD DESCRIPTION",
    )
    assert snapshots["interaction_features"].select("purchase_events", "units", "gross_sales").row(0) == (
        1,
        4,
        6.0,
    )
    assert snapshots["customer_features"]["historical_events"].to_list() == [1]
    with pytest.raises(ValueError, match="No purchase events"):
        feature_reference_end(events_df.head(0), settings.temporal)
    with pytest.raises(ValueError, match="must end before"):
        feature_reference_end(events_df.tail(1), settings.temporal)


def test_download_retries_and_reads_only_workbook(fixture_workbook: Path, tmp_path: Path) -> None:
    archive_file = BytesIO()
    with ZipFile(archive_file, mode="w") as archive:
        archive.write(fixture_workbook, "nested/online_retail_II.xlsx")
        archive.writestr("../outside", "ignored")
    destination = tmp_path / "download" / "workbook.xlsx"
    with (
        patch(
            "retailai.data.ingestion.urlopen",
            side_effect=[URLError("temporary"), BytesIO(archive_file.getvalue())],
        ) as get,
        patch("retailai.data.ingestion.sleep") as retry_wait,
    ):
        download_workbook(destination, timeout=1.5, attempts=3)
        assert get.call_count == 2
        assert get.call_args.kwargs["timeout"] == 1.5
        retry_wait.assert_called_once_with(1)
    assert destination.read_bytes() == fixture_workbook.read_bytes()
    with patch("retailai.data.ingestion.urlopen") as get:
        download_workbook(destination, timeout=1.5, attempts=3)
        get.assert_not_called()
    destination.unlink()
    with patch("retailai.data.ingestion.urlopen", side_effect=HTTPError("url", 404, "missing", {}, None)) as get:
        with pytest.raises(HTTPError):
            download_workbook(destination, timeout=1.5, attempts=3)
        get.assert_called_once()


def test_offline_requires_cached_workbook(settings: Settings, tmp_path: Path) -> None:
    with patch("retailai.data.ingestion.download_workbook") as download:
        with pytest.raises(FileNotFoundError, match="offline"):
            ingest(settings, tmp_path / "output", offline=True)
    download.assert_not_called()
