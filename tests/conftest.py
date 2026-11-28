import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest
import xlsxwriter

from retailai.config import CandidateSettings, Paths, RunSettings, Settings, Temporal
from retailai.contracts import WORKBOOK_COLUMNS, WORKSHEETS

os.environ.setdefault("POLARS_MAX_THREADS", "2")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        paths=Paths(
            workbook=tmp_path / "online_retail_II.xlsx",
            dataset_dir=tmp_path / "processed",
            artifact_dir=tmp_path / "artifacts",
        ),
        temporal=Temporal(
            train_cutoff=datetime(2011, 8, 1),
            selection_cutoff=datetime(2011, 10, 1),
            feature_reference_days=90,
        ),
        candidates=CandidateSettings(popularity_limit=20, top_k=(1, 3, 10)),
        run=RunSettings(polars_threads=2),
    )


@pytest.fixture
def write_workbook() -> Callable[[Path, list[list[tuple[object, ...]]]], Path]:
    def write(path: Path, sheets: list[list[tuple[object, ...]]]) -> Path:
        with xlsxwriter.Workbook(path) as workbook:
            date_style = workbook.add_format({"num_format": "yyyy-mm-dd hh:mm:ss"})
            for name, rows in zip(WORKSHEETS, sheets, strict=True):
                worksheet = workbook.add_worksheet(name)
                worksheet.write_row(0, 0, tuple(WORKBOOK_COLUMNS))
                for row_number, row in enumerate(rows, start=1):
                    for column, value in enumerate(row):
                        if isinstance(value, datetime):
                            worksheet.write_datetime(row_number, column, value, date_style)
                        else:
                            worksheet.write(row_number, column, value)
        return path

    return write


@pytest.fixture
def fixture_workbook(
    settings: Settings,
    write_workbook: Callable[[Path, list[list[tuple[object, ...]]]], Path],
) -> Path:
    return write_workbook(
        settings.paths.workbook,
        [
            [
                ("A1", "10001", "Old description", 2, datetime(2010, 12, 1, 10), 1.5, "00001", "UK"),
                ("A1", "10001", "Old description", 2, datetime(2010, 12, 1, 10), 1.5, "00001", "UK"),
                ("A2", "10002", "Train item", 1, datetime(2011, 7, 31, 10), 2, "00001", "UK"),
            ],
            [
                ("A1", "10001", "Old description", 2, datetime(2010, 12, 1, 10), 1.5, "00001", "UK"),
                ("A3", "10001", "New description", 1, datetime(2011, 8, 1), 2, "00001", "UK"),
                ("A4", "10003", "Tied invoice", 1, datetime(2011, 8, 1), 2, "00001", "UK"),
                ("A5", "10004", "Validation product", 1, datetime(2011, 8, 5), 2, "00001", "UK"),
                ("A6", "10002", "Train item", 1, datetime(2011, 10, 1), 2, "00001", "UK"),
                ("A7", "10004", "Validation product", 1, datetime(2011, 10, 4), 2, "00001", "UK"),
                ("B1", "10005", "Other customer's tied product", 1, datetime(2011, 8, 1), 2, 2.0, "UK"),
                ("B2", "10006", "Future item", 1, datetime(2011, 10, 9), 2, 2.0, "UK"),
            ],
        ],
    )
