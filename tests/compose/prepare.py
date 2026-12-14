import subprocess
from datetime import datetime
from pathlib import Path

import xlsxwriter

from retailai.config import load_settings
from retailai.contracts import WORKBOOK_COLUMNS, WORKSHEETS
from retailai.data.pipeline import resolve_run


def write_fixture(path: Path) -> None:
    purchases = [
        [
            ("book1", "2010-12-01T10:00", "10001", "007"),
            ("book1", "2010-12-01T10:00", "10002", "007"),
            ("book2", "2010-12-02T10:00", "10001", "007"),
            ("somethingelse", "2010-12-02T11:00", "10003", "002"),
            ("book3", "2010-12-02T12:00", "10001", "007"),
            ("book4", "2011-01-03T10:00", "10001", "007"),
        ],
        [
            ("book5", "2011-08-01T10:00", "10001", "007"),
            ("book6", "2011-08-03T10:00", "10001", "007"),
            ("book6", "2011-08-03T10:00", "10004", "007"),
            ("book7", "2011-08-04T10:00", "10005", "007"),
        ],
    ]
    with xlsxwriter.Workbook(path) as workbook:
        date_style = workbook.add_format({"num_format": "yyyy-mm-dd hh:mm:ss"})
        for name, sheet in zip(WORKSHEETS, purchases, strict=True):
            worksheet = workbook.add_worksheet(name)
            worksheet.write_row(0, 0, tuple(WORKBOOK_COLUMNS))
            for row, (invoice, timestamp, sku, customer) in enumerate(sheet, start=1):
                worksheet.write_row(row, 0, (invoice, sku, sku, 1, None, 2, customer, "UK"))
                worksheet.write_datetime(row, 4, datetime.fromisoformat(timestamp), date_style)


def main() -> None:
    settings = load_settings(Path("configs/base.yaml"), Path("configs/testing.yaml"))
    write_fixture(settings.paths.workbook)
    subprocess.run(["airflow", "db", "migrate"], check=True)
    subprocess.run(["airflow", "dags", "test", "prep_train_eval"], check=True)

    run = resolve_run(settings)
    bundle = settings.paths.artifact_dir / run.name / "models" / "two_tower_nn"
    if not (bundle / "evaluation_validation.json").is_file():
        raise RuntimeError(f"bookirflow did not produce the evaluation report in {bundle}")
    link = settings.paths.artifact_dir / "model"
    link.unlink(missing_ok=True)
    link.symlink_to(bundle, target_is_directory=True)


if __name__ == "__main__":
    main()
