from datetime import datetime, timedelta

import polars as pl
import pytest

from retailai.candidates.generation import generate_candidates
from retailai.config import CandidateSettings
from retailai.features.history import EventIndex
from retailai.features.product import product_categories

ANCHOR = datetime(2011, 8, 1)


@pytest.fixture
def index() -> EventIndex:
    return EventIndex(
        pl.DataFrame(
            [
                ("A", ANCHOR - timedelta(days=91), ["old"]),
                ("A", ANCHOR - timedelta(days=90), ["seen_a", "seen_b", "seen_c", "seen_d"]),
                ("A", ANCHOR - timedelta(days=30), ["seen_c"]),
                ("A", ANCHOR, ["seen_d"]),
                ("B", ANCHOR, ["catsss", "cat_b", "something", "nothing"]),
                ("B", ANCHOR - timedelta(days=1), ["something", "catsss", "dogss"]),
                ("A", ANCHOR + timedelta(seconds=1), ["future"]),
            ],
            schema=["customer_id", "event_timestamp", "product_ids"],
            orient="row",
        ),
        window_days=90,
    )


@pytest.mark.parametrize(
    ("customer", "anchor", "expected"),
    [
        ("A", ANCHOR, {"old", "seen_a", "seen_b", "seen_c", "seen_d"}),
        ("unknown", ANCHOR, set()),
        ("A", ANCHOR - timedelta(days=92), set()),
    ],
)
def test_events_through(index: EventIndex, customer, anchor, expected) -> None:
    assert {sku for event in index.events_through(customer, anchor) for sku in event.product_ids} == expected


@pytest.mark.parametrize(
    ("anchor", "present", "absent"),
    [
        (ANCHOR, {"seen_a": 1, "something": 2, "seen_d": 2}, {"future", "old"}),
        (ANCHOR + timedelta(microseconds=1), {"something": 2}, {"future", "old", "seen_a"}),
        (ANCHOR - timedelta(days=92), {}, {"old", "something"}),
    ],
)
def test_recent_counts(index: EventIndex, anchor, present, absent) -> None:
    counts = index.recent_product_counts(anchor)
    assert all(counts[sku] == count for sku, count in present.items())
    assert not counts.keys() & absent


CATEGORIES = {
    "seen_a": 0,
    "seen_b": 0,
    "seen_c": 1,
    "seen_d": 1,
    "catsss": 0,
    "dogss": 0,
    "cat_b": 1,
    "something": 2,
    "nothing": 2,
    "future": 1,
}


@pytest.mark.parametrize(
    ("categories", "favourites", "per_category", "fallback", "expected"),
    [
        (CATEGORIES, 1, 1, 1, {"cat_b", "catsss"}),
        (CATEGORIES, 1, 2, 1, {"cat_b", "catsss", "something"}),
        ({}, 1, 1, 1, {"catsss", "something"}),
        (CATEGORIES, 3, 25, 25, {"catsss", "dogss", "cat_b", "something", "nothing"}),
    ],
    ids=["basket-votes-not-line-counts", "category-shortfall", "no-categories", "catalog-shortfall"],
)
def test_generate_candidates(index, categories, favourites, per_category, fallback, expected) -> None:
    settings = CandidateSettings(
        num_favourite_categories_per_customer=favourites,
        num_candidates_per_category=per_category,
        num_popular_candidates_per_customer=fallback,
    )
    pool = generate_candidates(index, "A", ANCHOR, categories, settings)
    assert pool.seen == {"old", "seen_a", "seen_b", "seen_c", "seen_d"}
    assert pool.products - pool.seen == expected
    assert "future" not in pool.products


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        (
            {
                "product_semantic_cluster_distance_00": [0.2, 1.0],
                "product_semantic_cluster_distance_01": [0.3, 0.1],
            },
            {"P": 0, "Q": 1},
        ),
        ({}, {}),
        ({"product_semantic_cluster_distance_00": [None, None]}, {}),
    ],
    ids=["nearest", "clustering-disabled", "before-fit"],
)
def test_product_categories(columns, expected) -> None:
    assert product_categories(pl.DataFrame({"product_id": ["P", "Q"], **columns})) == expected
