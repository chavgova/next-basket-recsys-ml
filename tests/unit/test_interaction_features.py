from datetime import datetime, timedelta

import polars as pl
import pytest

from retailai.features.interaction import (
    feature_customer_product_count_last_3,
    feature_customer_product_event_count,
    feature_customer_product_frequency,
    feature_customer_product_mean_reorder_days,
    feature_customer_product_recency_days,
    feature_product_in_last_event,
    feature_purchased_before,
    feature_reorder_interval_available,
)

ANCHOR = datetime(2021, 4, 1, 12)


def purchase_events(event_numbers: list[int], total: int) -> pl.DataFrame:
    return pl.DataFrame(
        {"_event_number": event_numbers, "_customer_events": [total] * len(event_numbers)},
        schema={"_event_number": pl.UInt32, "_customer_events": pl.UInt32},
    )


@pytest.mark.parametrize(
    ("num_purchases", "expected"),
    [
        (3, True),
        (0, False),
        (1, True),
    ],
    ids=["repeat-purchase", "unseen-pair", "first-purchase"],
)
def test_purchased_before(num_purchases, expected):
    pairs_df = pl.DataFrame({"customer_product_event_count": [num_purchases]})
    assert pairs_df.select(feature_purchased_before()).item() is expected


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        ([1, 3, 5], 3),
        ([1], 1),
        ([], 0),
    ],
    ids=["repeat-purchases", "one-purchase", "unseen-pair"],
)
def test_customer_product_event_count(events, expected):
    assert purchase_events(events, 5).select(feature_customer_product_event_count()).item() == expected


@pytest.mark.parametrize(
    ("events", "total", "expected"),
    [
        ([1, 3], 5, 0.4),
        ([1], 1, 1.0),
        ([], 0, None),
    ],
    ids=["some-events", "every-event", "no-history-before-candidate-fill"],
)
def test_customer_product_frequency(events, total, expected):
    assert purchase_events(events, total).select(feature_customer_product_frequency()).item() == expected


@pytest.mark.parametrize(
    ("last_purchase", "expected"),
    [
        (ANCHOR - timedelta(days=2, hours=12), 2.5),
        (ANCHOR, 0),
        (None, None),
    ],
    ids=["past-purchase", "in-anchor", "unseen-pair"],
)
def test_customer_product_recency_days(last_purchase, expected):
    pairs_df = pl.DataFrame({"last_purchase": [last_purchase]}, schema={"last_purchase": pl.Datetime})
    assert pairs_df.select(feature_customer_product_recency_days(ANCHOR)).item() == expected


@pytest.mark.parametrize(
    ("events", "total", "expected"),
    [
        ([5, 1, 3], 5, True),
        ([1, 3], 5, False),
        ([], 0, False),
    ],
    ids=["anchor-in-unsorted-history", "earlier-purchase-only", "unseen-pair"],
)
def test_product_in_last_event(events, total, expected):
    assert purchase_events(events, total).select(feature_product_in_last_event()).item() is expected


@pytest.mark.parametrize(
    ("events", "total", "expected"),
    [
        ([5, 1], 6, 1),
        ([3, 4], 6, 1),
        ([1, 2], 2, 2),
        ([], 0, 0),
    ],
    ids=["recent-and-old", "three-event-boundary", "history-shorter-than-three", "unseen-pair"],
)
def test_customer_product_count_last_3(events, total, expected):
    assert purchase_events(events, total).select(feature_customer_product_count_last_3()).item() == expected


@pytest.mark.parametrize(
    ("count", "first_purchase", "last_purchase", "expected"),
    [
        (3, ANCHOR - timedelta(days=5), ANCHOR, 2.5),
        (2, ANCHOR - timedelta(hours=6), ANCHOR, 0.25),
        (1, ANCHOR, ANCHOR, None),
        (0, None, None, None),
    ],
    ids=["multiple-gaps", "one-fractional-gap", "one-purchase", "unseen-pair"],
)
def test_customer_product_mean_reorder_days(count, first_purchase, last_purchase, expected):
    pairs_df = pl.DataFrame(
        {
            "customer_product_event_count": [count],
            "first_purchase": [first_purchase],
            "last_purchase": [last_purchase],
        },
        schema={
            "customer_product_event_count": pl.UInt32,
            "first_purchase": pl.Datetime,
            "last_purchase": pl.Datetime,
        },
    )
    assert pairs_df.select(feature_customer_product_mean_reorder_days()).item() == expected


@pytest.mark.parametrize(
    ("num_purchases", "expected"),
    [
        (4, True),
        (2, True),
        (1, False),
        (0, False),
    ],
    ids=["repeat-history", "minimum-history", "no-gap", "unseen-pair"],
)
def test_reorder_interval_available(num_purchases, expected):
    pairs_df = pl.DataFrame({"customer_product_event_count": [num_purchases]})
    assert pairs_df.select(feature_reorder_interval_available()).item() is expected
