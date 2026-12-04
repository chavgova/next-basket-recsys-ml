from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from heapq import nsmallest
from operator import attrgetter

import polars as pl


@dataclass(frozen=True)
class History:
    frequencies: Counter[str]
    last_purchase: dict[str, int]
    previous_basket: tuple[str, ...]


@dataclass(frozen=True)
class PurchaseEvent:
    timestamp: datetime
    product_ids: tuple[str, ...]


@dataclass(frozen=True)
class Popularity:
    lifetime: tuple[str, ...]
    recent: tuple[str, ...]
    catalog_size: int


class EventIndex:
    def __init__(self, events_df: pl.DataFrame, *, window_days: int, popularity_limit: int = 100) -> None:
        self.window = timedelta(days=window_days)
        self.popularity_limit = popularity_limit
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
        self.popularity = lru_cache(maxsize=256)(self._popularity)

    def latest_event(self, customer_id: str) -> datetime | None:
        events = self.customer_events.get(customer_id)
        return events[-1].timestamp if events else None

    def events_through(self, customer_id: str, anchor: datetime) -> list[PurchaseEvent]:
        events = self.customer_events.get(customer_id, [])
        eligible = bisect_right(events, anchor, key=attrgetter("timestamp"))
        return events[:eligible]

    def history(self, customer_id: str, anchor: datetime) -> History:
        frequencies: Counter[str] = Counter()
        last_purchase: dict[str, int] = {}
        previous_basket: tuple[str, ...] = ()
        for event_number, event in enumerate(self.events_through(customer_id, anchor), start=1):
            frequencies.update(event.product_ids)
            last_purchase.update(dict.fromkeys(event.product_ids, event_number))
            previous_basket = event.product_ids
        return History(frequencies, last_purchase, previous_basket)

    def is_checkout(self, customer_id: str, anchor: datetime) -> bool:
        events = self.customer_events.get(customer_id, [])
        index = bisect_left(events, anchor, key=attrgetter("timestamp"))
        return index < len(events) and events[index].timestamp == anchor

    def known_product(self, product_id: str, anchor: datetime) -> bool:
        timestamps = self.product_times.get(product_id)
        return bool(timestamps and timestamps[0] <= anchor)

    def _product_counts(self, anchor: datetime) -> Iterator[tuple[str, int, int]]:
        earliest = anchor - self.window
        # Include the whole timestamp group, even for the anchor customer's first checkout.
        for product_id, timestamps in self.product_times.items():
            lifetime = bisect_right(timestamps, anchor)
            if lifetime:
                recent = lifetime - bisect_left(timestamps, earliest, hi=lifetime)
                yield product_id, lifetime, recent

    def recent_product_counts(self, anchor: datetime) -> dict[str, int]:
        return {product_id: recent for product_id, _, recent in self._product_counts(anchor) if recent}

    def _popularity(self, anchor: datetime) -> Popularity:
        lifetime_counts: dict[str, int] = {}
        recent_counts: dict[str, int] = {}
        for product_id, lifetime, recent in self._product_counts(anchor):
            lifetime_counts[product_id] = lifetime
            if recent:
                recent_counts[product_id] = recent
        lifetime_top = nsmallest(
            self.popularity_limit, lifetime_counts, key=lambda sku: (-lifetime_counts[sku], sku)
        )
        recent_top = nsmallest(self.popularity_limit, recent_counts, key=lambda sku: (-recent_counts[sku], sku))
        return Popularity(tuple(lifetime_top), tuple(recent_top), len(lifetime_counts))
