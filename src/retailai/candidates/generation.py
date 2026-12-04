from collections import Counter
from dataclasses import dataclass
from datetime import datetime

from retailai.config import CandidateSettings
from retailai.features.history import EventIndex, History, Popularity


def baseline_candidate_products(history: History, popularity: Popularity) -> set[str]:
    return set(history.frequencies).union(popularity.recent)


@dataclass(frozen=True)
class CandidatePool:
    seen: set[str]
    products: set[str]
    recent_counts: dict[str, int]


def generate_candidates(
    index: EventIndex,
    customer_id: str,
    anchor: datetime,
    category_by_sku: dict[str, int],
    settings: CandidateSettings,
) -> CandidatePool:
    seen: set[str] = set()
    votes: Counter[int] = Counter()
    for event in index.events_through(customer_id, anchor):
        seen.update(event.product_ids)
        # One vote per category in a basket.
        votes.update({category_by_sku[sku] for sku in event.product_ids if sku in category_by_sku})

    favourites = sorted(votes, key=lambda group: (-votes[group], group))[
        : settings.num_favourite_categories_per_customer
    ]
    per_category = settings.num_candidates_per_category
    budget = (
        settings.num_favourite_categories_per_customer * per_category
        + settings.num_popular_candidates_per_customer
    )

    recent_counts = index.recent_product_counts(anchor)
    popular_unseen = sorted(recent_counts.keys() - seen, key=lambda sku: (-recent_counts[sku], sku))
    quotas = dict.fromkeys(favourites, per_category)
    discovery: set[str] = set()
    for sku in popular_unseen:
        group = category_by_sku.get(sku)
        if group is not None and quotas.get(group, 0) > 0:
            discovery.add(sku)
            quotas[group] -= 1

    # Fill shortfalls with popular unseen products, starting outside the favourite categories.
    remaining = [sku for sku in popular_unseen if sku not in discovery]
    remaining.sort(key=lambda sku: category_by_sku.get(sku) in quotas)
    discovery.update(remaining[: budget - len(discovery)])
    return CandidatePool(seen=seen, products=seen | discovery, recent_counts=recent_counts)
