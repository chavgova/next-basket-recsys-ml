from datetime import datetime, timedelta
from math import log2

import polars as pl
import pytest

from retailai.candidates.generation import candidate_products
from retailai.config import CandidateSettings
from retailai.evaluation.metrics import ranking_metrics
from retailai.evaluation.reporting import evaluate_baselines
from retailai.features.history import EventIndex
from retailai.models.baselines import Baseline, rank_products
from retailai.serving.predictor import Predictor

ANCHOR = datetime(2011, 8, 1)


@pytest.fixture
def events_df() -> pl.DataFrame:
    return pl.DataFrame(
        [
            ("A", ANCHOR - timedelta(days=90, seconds=1), ["old"]),
            ("A", ANCHOR - timedelta(days=90), ["boundary", "repeat"]),
            ("B", ANCHOR, ["simultaneous", "outside"]),
            ("A", ANCHOR, ["repeat", "last"]),
            ("A", ANCHOR + timedelta(days=1), ["future"]),
        ],
        schema=["customer_id", "event_timestamp", "product_ids"],
        orient="row",
    )


def test_candidates_and_rankings_respect_anchor(events_df: pl.DataFrame) -> None:
    index = EventIndex(events_df, window_days=90, popularity_limit=20)
    history = index.history("A", ANCHOR)
    popularity = index.popularity(ANCHOR)
    assert history.frequencies == {"repeat": 2, "old": 1, "boundary": 1, "last": 1}
    assert history.previous_basket == ("repeat", "last")
    assert popularity.lifetime == ("repeat", "boundary", "last", "old", "outside", "simultaneous")
    assert popularity.recent == ("repeat", "boundary", "last", "outside", "simultaneous")
    assert index.known_product("simultaneous", ANCHOR)
    assert not index.known_product("future", ANCHOR)
    assert not index.known_product("unknown", ANCHOR)
    assert candidate_products(history, popularity, CandidateSettings(policy="history_only")) == set(
        history.frequencies
    )
    assert candidate_products(history, popularity, CandidateSettings(policy="recent_only")) == set(
        popularity.recent
    )
    assert candidate_products(history, popularity, CandidateSettings()) == set(popularity.lifetime)
    assert rank_products(Baseline.PREVIOUS_BASKET, history, popularity, 4) == ("repeat", "last")
    assert rank_products(Baseline.PERSONAL_FREQUENCY, history, popularity, 4) == (
        "repeat",
        "last",
        "boundary",
        "old",
    )
    assert rank_products(Baseline.PERSONAL_RECENT, history, popularity, 5) == (
        "repeat",
        "outside",
        "last",
        "simultaneous",
        "boundary",
    )


def test_predictor_history_and_fallback(events_df: pl.DataFrame) -> None:
    predictor = Predictor(EventIndex(events_df, window_days=90, popularity_limit=20), CandidateSettings())
    request = predictor.predict("A", anchor=ANCHOR, top_k=3)
    assert [recommendation.product_id for recommendation in request.recommendations] == [
        "repeat",
        "outside",
        "last",
    ]
    assert [recommendation.previously_purchased for recommendation in request.recommendations] == [
        True,
        False,
        True,
    ]
    fallback = predictor.predict("unseen", anchor=ANCHOR, top_k=3)
    assert fallback.baseline is Baseline.GLOBAL_RECENT and not fallback.has_personal_history
    assert predictor.predict("A").prediction_timestamp == ANCHOR + timedelta(days=1)
    narrow = Predictor.from_events(events_df, CandidateSettings(popularity_limit=2, top_k=(1, 2)))
    assert len(narrow.predict("A", anchor=ANCHOR).recommendations) == 2
    with pytest.raises(ValueError, match="completed shopping event"):
        predictor.predict("A", anchor=ANCHOR + timedelta(seconds=1))
    with pytest.raises(ValueError, match="dataset watermark"):
        predictor.predict("A", anchor=ANCHOR + timedelta(days=2))
    with pytest.raises(ValueError, match="top_k"):
        predictor.predict("A", top_k=0)
    with pytest.raises(ValueError, match="blank"):
        predictor.predict("  ")
    with pytest.raises(ValueError, match="workbook wall time"):
        predictor.predict("A", anchor=datetime.fromisoformat("2011-08-01T00:00:00+00:00"))
    empty = Predictor(EventIndex(events_df.head(0), window_days=90, popularity_limit=20), CandidateSettings())
    with pytest.raises(ValueError, match="No shopping events"):
        empty.predict("A")


def test_metrics_keep_missed_and_cold_products_in_denominators() -> None:
    score = ranking_metrics(("A", "irrelevant", "B"), {"A", "B", "C"}, {"A"}, 4)
    assert score.recall == pytest.approx(2 / 3)
    assert score.precision == 0.5
    assert score.ndcg == pytest.approx(1.5 / (1 + 1 / log2(3) + 0.5))
    assert score.ap_at_k == pytest.approx((1 + 2 / 3) / 3)
    assert score.repeat_recall == 1
    assert score.discovery_recall == 0.5
    assert ranking_metrics((), {"A"}, set(), 1).repeat_recall is None
    assert ranking_metrics(("A",), {"A"}, {"A"}, 1).discovery_recall is None
    with pytest.raises(ValueError, match="unique"):
        ranking_metrics(("A", "A"), {"A"}, {"A"}, 2)
    with pytest.raises(ValueError, match="nonempty"):
        ranking_metrics((), set(), set(), 1)


def test_evaluation_uses_only_one_deployment_valid_split(events_df: pl.DataFrame) -> None:
    contexts_df = pl.DataFrame(
        [
            ("A", ANCHOR, ["future"], "validation", True),
            ("A", ANCHOR, ["repeat"], "validation", False),
            ("A", ANCHOR, ["simultaneous"], "test", True),
        ],
        schema=["customer_id", "anchor_timestamp", "target_product_ids", "target_split", "deployment_eligible"],
        orient="row",
    )
    settings = CandidateSettings()
    validation = evaluate_baselines(events_df, contexts_df, settings)
    assert validation["split"] == "validation"
    assert validation["contexts"] == 1
    assert validation["candidate_coverage"]["anchor_catalog_recall_ceiling"] == 0
    assert validation["candidate_coverage"]["discovery_recall"] == 0
    test = evaluate_baselines(events_df, contexts_df, settings, unlock_test=True)
    assert test["split"] == "test"
    assert test["contexts"] == 1
    assert test["candidate_coverage"]["discovery_recall"] == 1
    assert evaluate_baselines(events_df, contexts_df.head(0), settings)["contexts"] == 0
