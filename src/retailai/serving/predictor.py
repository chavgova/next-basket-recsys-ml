from dataclasses import dataclass
from datetime import datetime
from typing import Self

import polars as pl

from retailai.candidates.generation import candidate_products
from retailai.config import CandidateSettings
from retailai.features.history import EventIndex, History, Popularity
from retailai.models.baselines import Baseline, rank_products


@dataclass(frozen=True)
class Recommendation:
    product_id: str
    rank: int
    previously_purchased: bool


@dataclass(frozen=True)
class Prediction:
    customer_id: str
    prediction_timestamp: datetime
    baseline: Baseline
    has_personal_history: bool
    recommendations: list[Recommendation]


class Predictor:
    def __init__(self, index: EventIndex, settings: CandidateSettings) -> None:
        self.index = index
        self.settings = settings

    @classmethod
    def from_events(cls, events_df: pl.DataFrame, settings: CandidateSettings) -> Self:
        index = EventIndex(
            events_df,
            window_days=settings.popularity_window_days,
            popularity_limit=settings.popularity_limit,
        )
        return cls(index, settings)

    def rank(self, rule: Baseline, history: History, popularity: Popularity, top_k: int) -> tuple[str, ...]:
        candidates = (
            candidate_products(history, popularity, self.settings) if rule is Baseline.PERSONAL_RECENT else None
        )
        return rank_products(rule, history, popularity, top_k, allowed=candidates)

    def predict(
        self,
        customer_id: str,
        *,
        anchor: datetime | None = None,
        top_k: int | None = None,
        rule: Baseline = Baseline.PERSONAL_RECENT,
    ) -> Prediction:

        if not customer_id.strip():
            raise ValueError("customer_id cannot be blank")

        if top_k is None:
            top_k = 10 if 10 in self.settings.top_k else max(self.settings.top_k)

        if not 1 <= top_k <= self.settings.popularity_limit:
            raise ValueError(f"top_k must be between 1 and {self.settings.popularity_limit}")

        latest = self.index.latest_timestamp

        if latest is None:
            raise ValueError("No shopping events are available")

        anchor = anchor or self.index.latest_event(customer_id) or latest

        if anchor.tzinfo is not None:
            raise ValueError("Prediction timestamps must use naive workbook wall time")

        if anchor > latest:
            raise ValueError("Prediction timestamp is after the dataset watermark")

        history = self.index.history(customer_id, anchor)

        if history.frequencies and not self.index.is_checkout(customer_id, anchor):
            raise ValueError("Prediction timestamp must be a completed shopping event for this customer")

        effective_rule = rule if history.frequencies else Baseline.GLOBAL_RECENT
        ranked = self.rank(effective_rule, history, self.index.popularity(anchor), top_k)

        return Prediction(
            customer_id,
            anchor,
            effective_rule,
            bool(history.frequencies),
            [
                Recommendation(product_id, rank, product_id in history.frequencies)
                for rank, product_id in enumerate(ranked, start=1)
            ],
        )
