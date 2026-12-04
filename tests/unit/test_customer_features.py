from datetime import datetime, timedelta

import polars as pl
import pytest

from retailai.features.customer import (
    feature_cadence_available,
    feature_customer_mean_basket_size,
    feature_customer_mean_event_value,
    feature_customer_mean_gap_days,
    feature_customer_median_gap_days,
    feature_customer_repeat_ratio,
    feature_customer_tenure_days,
    feature_customer_total_spend,
    feature_customer_unique_skus,
    feature_history_event_count,
)

START = datetime(2021, 1, 1, 8)


def checkout_rows(customers: list[str], days: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "customer_id": customers,
            "event_timestamp": [START + timedelta(days=day) for day in days],
        },
        schema={"customer_id": pl.String, "event_timestamp": pl.Datetime("us")},
    )


@pytest.mark.parametrize(
    ("customers", "days", "expected"),
    [
        (["A", "A", "A"], [0, 3, 5], [1, 2, 3]),
        (["A"], [0], [1]),
        (["A", "B", "A"], [3, 0, 0], [2, 1, 1]),
    ],
    ids=["multiple-checkouts", "first-checkout", "interleaved-out-of-order"],
)
def test_history_event_count(customers, days, expected):
    assert checkout_rows(customers, days).select(feature_history_event_count()).to_series().to_list() == expected


@pytest.mark.parametrize(
    ("elapsed", "expected"),
    [
        (timedelta(days=12, hours=12), 12.5),
        (timedelta(0), 0),
        (timedelta(microseconds=500_000), 0.5 / 86_400),
    ],
    ids=["fractional-days", "first-checkout", "subsecond"],
)
def test_customer_tenure_days(elapsed, expected):
    events_df = pl.DataFrame({"first_event": [START], "event_timestamp": [START + elapsed]})
    assert events_df.select(feature_customer_tenure_days()).item() == pytest.approx(expected)


@pytest.mark.parametrize(
    ("customers", "days", "sales", "expected"),
    [
        (["A", "A", "A"], [0, 1, 2], [4.5, 2.5, 3], [4.5, 7, 10]),
        (["A"], [0], [7.25], [7.25]),
        (["A", "B", "A"], [7, 0, 3], [2, 100, 4], [6, 100, 4]),
    ],
    ids=["running-total", "single-checkout", "interleaved-out-of-order"],
)
def test_customer_total_spend(customers, days, sales, expected):
    events_df = checkout_rows(customers, days).with_columns(pl.Series("gross_sales", sales, dtype=pl.Float64))
    assert events_df.select(feature_customer_total_spend()).to_series().to_list() == expected


@pytest.mark.parametrize(
    ("spend", "count", "expected"),
    [
        (24.5, 3, 24.5 / 3),
        (3.125, 1, 3.125),
        (0.03, 2, 0.015),
    ],
    ids=["multiple-events", "single-event", "fractional-currency"],
)
def test_customer_mean_event_value(spend, count, expected):
    history_df = pl.DataFrame({"customer_total_spend": [spend], "history_event_count": [count]})
    assert history_df.select(feature_customer_mean_event_value()).item() == pytest.approx(expected)


@pytest.mark.parametrize(
    ("items", "count", "expected"),
    [
        (10, 4, 2.5),
        (12, 1, 12),
        (6, 6, 1),
    ],
    ids=["mixed-sizes", "single-basket", "all-single-item"],
)
def test_customer_mean_basket_size(items, count, expected):
    history_df = pl.DataFrame({"_item_count": [items], "history_event_count": [count]})
    assert history_df.select(feature_customer_mean_basket_size()).item() == expected


@pytest.mark.parametrize(
    ("customers", "days", "new_products", "expected"),
    [
        (["A", "A", "A"], [0, 1, 2], [2, 1, None], [2, 3, 3]),
        (["A"], [0], [1], [1]),
        (["A", "B", "A"], [2, 0, 0], [None, 4, 3], [3, 4, 3]),
    ],
    ids=["new-and-repeat-skus", "single-sku", "repeat-only-and-interleaved"],
)
def test_customer_unique_skus(customers, days, new_products, expected):
    history_df = checkout_rows(customers, days).with_columns(
        pl.Series("_new_products", new_products, dtype=pl.UInt32)
    )
    assert history_df.select(feature_customer_unique_skus()).to_series().to_list() == expected


@pytest.mark.parametrize(
    ("unique_skus", "item_count", "expected"),
    [
        (3, 7, 4 / 7),
        (5, 5, 0),
        (1, 4, 0.75),
    ],
    ids=["mixed-history", "all-new", "one-sku-repurchased"],
)
def test_customer_repeat_ratio(unique_skus, item_count, expected):
    history_df = pl.DataFrame({"customer_unique_skus": [unique_skus], "_item_count": [item_count]})
    assert history_df.select(feature_customer_repeat_ratio()).item() == pytest.approx(expected)


@pytest.mark.parametrize(
    ("tenure", "events", "expected"),
    [
        (8.5, 4, pytest.approx(8.5 / 3)),
        (0, 1, None),
        (0.25, 2, 0.25),
    ],
    ids=["multiple-gaps", "no-gap", "one-fractional-gap"],
)
def test_customer_mean_gap_days(tenure, events, expected):
    history_df = pl.DataFrame({"customer_tenure_days": [tenure], "history_event_count": [events]})
    assert history_df.select(feature_customer_mean_gap_days()).item() == expected


@pytest.mark.parametrize(
    ("customers", "days", "gaps", "expected"),
    [
        (["A", "A", "A", "A"], [0, 1, 5, 7], [None, 1, 4, 2], [None, 1, 2.5, 2]),
        (["A"], [0], [None], [None]),
        (["A", "B", "A"], [1, 0, 0], [0.25, None, None], [0.25, None, None]),
    ],
    ids=["odd-and-even-histories", "no-gap", "fractional-gap-isolated-by-customer"],
)
def test_customer_median_gap_days(customers, days, gaps, expected):
    history_df = checkout_rows(customers, days).with_columns(pl.Series("_gap_days", gaps, dtype=pl.Float64))
    assert history_df.select(feature_customer_median_gap_days()).to_series().to_list() == expected


@pytest.mark.parametrize(
    ("previous", "expected"),
    [
        ([START, START + timedelta(days=2)], [True, True]),
        ([None], [False]),
        ([None, START], [False, True]),
    ],
    ids=["available", "first-checkout", "mixed-availability"],
)
def test_cadence_available(previous, expected):
    history_df = pl.DataFrame({"_previous": previous}, schema={"_previous": pl.Datetime("us")})
    assert history_df.select(feature_cadence_available()).to_series().to_list() == expected
