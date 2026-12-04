from collections import Counter
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from retailai.config import Settings
from retailai.contracts import Split
from retailai.data.supervised import build_day_pairs, record_retrieval, summarize_retrieval
from retailai.features.history import EventIndex

ANCHOR = datetime(2011, 8, 1)


@pytest.mark.parametrize(
    ("target", "split", "expected"),
    [
        (["repeat", "new"], Split.TRAIN, {("repeat", 1), ("new", 1), ("neg", 0), ("neg2", 0)}),
        (["future"], Split.TRAIN, set()),
        (["future"], Split.VALIDATION, {("repeat", 0), ("new", 0), ("neg", 0), ("neg2", 0)}),
    ],
    ids=["positives-kept", "train-zero-hits", "validation-zero-hits"],
)
def test_day_pairs(settings: Settings, target, split, expected) -> None:
    events = pl.DataFrame(
        [
            ("A", ANCHOR, ["repeat"]),
            ("B", ANCHOR, ["new", "neg", "neg2"]),
            ("A", ANCHOR + timedelta(minutes=1), ["future"]),
        ],
        schema=["customer_id", "event_timestamp", "product_ids"],
        orient="row",
    )
    index = EventIndex(events, window_days=90)
    contexts = pl.DataFrame({"customer_id": ["A"], "anchor_timestamp": [ANCHOR], "target_product_ids": [target]})
    audit = Counter()
    pairs = build_day_pairs(contexts, index, {}, settings, split, np.random.default_rng(42), audit, 1)
    assert set(pairs.select("product_id", "label").iter_rows()) == expected
    assert audit["target_items"] == len(target)
    assert audit["contexts_without_hits"] == int(target == ["future"])


def test_sampling_is_repeatable_and_validation_keeps_every_negative(settings: Settings) -> None:
    events = pl.DataFrame(
        [
            ("A", ANCHOR, ["repeat"]),
            ("B", ANCHOR, ["one", "two", "three", "four"]),
        ],
        schema=["customer_id", "event_timestamp", "product_ids"],
        orient="row",
    )
    index = EventIndex(events, window_days=90)
    context = pl.DataFrame(
        {"customer_id": ["A"], "anchor_timestamp": [ANCHOR], "target_product_ids": [["repeat"]]}
    )

    def build(split: Split) -> pl.DataFrame:
        return build_day_pairs(context, index, {}, settings, split, np.random.default_rng(42), Counter(), 1)

    train = build(Split.TRAIN)
    assert train.equals(build(Split.TRAIN))
    assert train["label"].to_list() == [1, 0]
    assert build(Split.VALIDATION).height == 5


@pytest.mark.parametrize(
    ("pool", "target", "seen", "expected"),
    [
        ({"A", "B"}, {"A", "B", "C"}, {"A"}, (2 / 3, 1.0, 0.5)),
        ({"A"}, {"C"}, {"A"}, (0.0, None, 0.0)),
        (set(), set(), set(), (None, None, None)),
    ],
    ids=["partial-coverage", "no-repeats", "empty-pool-and-target"],
)
def test_retrieval_summary(pool, target, seen, expected) -> None:
    totals = Counter()
    record_retrieval(totals, pool, target, seen)
    report = summarize_retrieval(totals)
    assert tuple(report[f"{name}_recall"] for name in ("target", "repeat", "discovery")) == expected
    assert report["mean_candidates"] == len(pool)
    assert summarize_retrieval(Counter())["mean_candidates"] is None
