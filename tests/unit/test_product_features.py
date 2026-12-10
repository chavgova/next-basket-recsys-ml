from datetime import datetime, timedelta

import polars as pl
import pytest

from retailai.features.product import (
    feature_product_age_days,
    feature_product_event_count,
    feature_product_event_count_90d,
    feature_product_last_price,
    feature_product_unique_customers,
)

ANCHOR = datetime(2021, 4, 1, 12)


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        (["A", "B", "B"], 3),
        (["A"], 1),
        ([], 0),
    ],
    ids=["repeat-buyer", "first-event", "no-events"],
)
def test_product_event_count(events, expected):
    items_df = pl.DataFrame({"customer_id": events}, schema={"customer_id": pl.String})
    assert items_df.select(feature_product_event_count()).item() == expected


@pytest.mark.parametrize(
    ("offsets", "expected"),
    [
        ([timedelta(days=-3), timedelta(days=-2), timedelta(days=-92)], 2),
        ([timedelta(days=-90), timedelta(days=-90, microseconds=-1)], 1),
        ([timedelta(0), timedelta(microseconds=1)], 1),
        ([], 0),
    ],
    ids=["recent-and-old", "exact-lower-bound", "anchor-and-future", "no-events"],
)
def test_product_event_count_90d(offsets, expected):
    items_df = pl.DataFrame(
        {"event_timestamp": [ANCHOR + gap for gap in offsets]}, schema={"event_timestamp": pl.Datetime}
    )
    assert items_df.select(feature_product_event_count_90d(ANCHOR)).item() == expected


@pytest.mark.parametrize(
    ("customers", "expected"),
    [
        (["A", "B", "A", "C"], 3),
        (["A", "A", "A"], 1),
        ([], 0),
    ],
    ids=["several-buyers", "same-buyer", "no-buyers"],
)
def test_product_unique_customers(customers, expected):
    items_df = pl.DataFrame({"customer_id": customers}, schema={"customer_id": pl.String})
    assert items_df.select(feature_product_unique_customers()).item() == expected


@pytest.mark.parametrize(
    ("first_event", "expected"),
    [
        (ANCHOR - timedelta(days=6, hours=12), 6.5),
        (ANCHOR, 0),
        (None, None),
    ],
    ids=["established-product", "first-seen-at-anchor", "unseen-product"],
)
def test_product_age_days(first_event, expected):
    products_df = pl.DataFrame({"first_event": [first_event]}, schema={"first_event": pl.Datetime})
    assert products_df.select(feature_product_age_days(ANCHOR)).item() == expected


@pytest.mark.parametrize(
    ("observations", "expected"),
    [
        ([(0, -10, "A", 3.5), (-1, -1, "B", 15)], 3.5),
        ([(0, 0, "A", 2), (0, -1, "Z", 5)], 2),
        ([(0, 0, "B", 7), (0, 0, "A", 12), (0, 0, "B", 6)], 7),
        ([], None),
    ],
    ids=["completion-order", "tied-close-later-line", "exact-tie", "no-priced-lines"],
)
def test_product_last_price(observations, expected):
    lines_df = pl.DataFrame(
        [
            (ANCHOR + timedelta(minutes=close), ANCHOR + timedelta(minutes=line), invoice_id, price)
            for close, line, invoice_id, price in observations
        ],
        schema={
            "invoice_completed_at": pl.Datetime,
            "invoice_timestamp": pl.Datetime,
            "invoice_id": pl.String,
            "unit_price": pl.Float64,
        },
        orient="row",
    )
    assert lines_df.select(feature_product_last_price()).item() == expected
