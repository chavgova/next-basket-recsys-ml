from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from operator import attrgetter

import polars as pl


@dataclass(frozen=True)
class PurchaseEvent:
    timestamp: datetime
    product_ids: tuple[str, ...]


class EventIndex:
    def __init__(self, events_df: pl.DataFrame, *, window_days: int) -> None:
        self.window = timedelta(days=window_days)
        self.customer_events: dict[str, list[PurchaseEvent]] = defaultdict(list)
        self.product_times: dict[str, list[datetime]] = defaultdict(list)
        self.latest_timestamp: datetime | None = None
        for customer_id, timestamp, product_ids in (
            events_df.select("customer_id", "event_timestamp", "product_ids")
            .sort("event_timestamp", "customer_id")
            .iter_rows()
        ):
            self.customer_events[customer_id].append(PurchaseEvent(timestamp, tuple(product_ids)))
            for product_id in product_ids:
                self.product_times[product_id].append(timestamp)
            self.latest_timestamp = timestamp

    def latest_event(self, customer_id: str) -> datetime | None:
        events = self.customer_events.get(customer_id)
        return events[-1].timestamp if events else None

    def events_through(self, customer_id: str, anchor: datetime) -> list[PurchaseEvent]:
        events = self.customer_events.get(customer_id, [])
        eligible = bisect_right(events, anchor, key=attrgetter("timestamp"))
        return events[:eligible]

    def is_checkout(self, customer_id: str, anchor: datetime) -> bool:
        events = self.customer_events.get(customer_id, [])
        index = bisect_left(events, anchor, key=attrgetter("timestamp"))
        return index < len(events) and events[index].timestamp == anchor

    def recent_product_counts(self, anchor: datetime) -> dict[str, int]:
        earliest = anchor - self.window
        counts = {}
        # Include all completed events at the anchor timestamp.
        for product_id, timestamps in self.product_times.items():
            end = bisect_right(timestamps, anchor)
            recent = end - bisect_left(timestamps, earliest, hi=end)
            if recent:
                counts[product_id] = recent
        return counts
