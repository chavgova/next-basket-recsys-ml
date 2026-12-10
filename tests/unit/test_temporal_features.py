from datetime import datetime

import polars as pl
import pytest

from retailai.features.temporal import feature_anchor_hour, feature_anchor_month, feature_anchor_weekday


@pytest.mark.parametrize(
    ("anchor", "expected"),
    [
        (datetime(2021, 6, 16, 12), 6),
        (datetime(2021, 1, 1), 1),
        (datetime(2021, 12, 31, 23, 59, 59), 12),
    ],
    ids=["midyear", "start-of-year", "end-of-year"],
)
def test_anchor_month(anchor, expected):
    assert pl.DataFrame({"anchor_timestamp": [anchor]}).select(feature_anchor_month()).item() == expected


@pytest.mark.parametrize(
    ("anchor", "expected"),
    [
        (datetime(2021, 6, 16, 12), 3),
        (datetime(2021, 6, 14), 1),
        (datetime(2021, 6, 20, 23, 59, 59), 7),
    ],
    ids=["wednesday", "iso-first-day", "iso-last-day"],
)
def test_anchor_weekday(anchor, expected):
    assert pl.DataFrame({"anchor_timestamp": [anchor]}).select(feature_anchor_weekday()).item() == expected


@pytest.mark.parametrize(
    ("anchor", "expected"),
    [
        (datetime(2021, 6, 16, 14, 42), 14),
        (datetime(2021, 6, 16), 0),
        (datetime(2021, 6, 16, 23, 59, 59), 23),
    ],
    ids=["afternoon", "midnight", "last-hour"],
)
def test_anchor_hour(anchor, expected):
    assert pl.DataFrame({"anchor_timestamp": [anchor]}).select(feature_anchor_hour()).item() == expected
