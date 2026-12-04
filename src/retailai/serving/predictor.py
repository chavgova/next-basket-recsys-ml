from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime

from retailai.features.history import EventIndex

BasketClassifier = Callable[[str, datetime], Iterable[str]]


@dataclass(frozen=True)
class Prediction:
    customer_id: str
    prediction_timestamp: datetime
    product_ids: list[str]


class Predictor:
    def __init__(self, index: EventIndex, classify: BasketClassifier) -> None:
        self.index = index
        self.classify = classify

    def predict(self, customer_id: str, *, anchor: datetime | None = None) -> Prediction:
        if not customer_id.strip():
            raise ValueError("customer_id cannot be blank")

        anchor = anchor if anchor is not None else self.index.latest_event(customer_id)
        if anchor is None:
            raise ValueError("No completed shopping event for this customer")
        if anchor.tzinfo is not None:
            raise ValueError("Prediction timestamps must use naive workbook wall time")
        if not self.index.is_checkout(customer_id, anchor):
            raise ValueError("Prediction timestamp must be a completed shopping event for this customer")

        # Stable serialization for an unordered basket
        product_ids = sorted(set(self.classify(customer_id, anchor)))
        return Prediction(customer_id, anchor, product_ids)
