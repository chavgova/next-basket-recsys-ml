from enum import StrEnum
from heapq import nsmallest

from retailai.features.history import History, Popularity


class Baseline(StrEnum):
    GLOBAL_LIFETIME = "global_lifetime"
    GLOBAL_RECENT = "global_recent"
    PREVIOUS_BASKET = "previous_basket"
    PERSONAL_FREQUENCY = "personal_frequency"
    PERSONAL_RECENT = "personal_recent"


def rank_products(
    rule: Baseline,
    history: History,
    popularity: Popularity,
    top_k: int,
    *,
    allowed: set[str] | None = None,
) -> tuple[str, ...]:
    if rule in (Baseline.GLOBAL_LIFETIME, Baseline.GLOBAL_RECENT):
        candidates = popularity.lifetime if rule is Baseline.GLOBAL_LIFETIME else popularity.recent
        return tuple(sku for sku in candidates if allowed is None or sku in allowed)[:top_k]

    history_products = tuple(sku for sku in history.frequencies if allowed is None or sku in allowed)
    if rule is Baseline.PREVIOUS_BASKET:
        return tuple(
            nsmallest(
                top_k,
                (sku for sku in history.previous_basket if allowed is None or sku in allowed),
                key=lambda sku: (-history.frequencies[sku], sku),
            )
        )
    personally_ranked = nsmallest(
        top_k,
        history_products,
        key=lambda sku: (-history.frequencies[sku], -history.last_purchase[sku], sku),
    )
    if rule is Baseline.PERSONAL_FREQUENCY:
        return tuple(personally_ranked)

    repeat = iter(personally_ranked)
    discovery = (
        sku for sku in popularity.recent if sku not in history.frequencies and (allowed is None or sku in allowed)
    )
    ranked = []
    for index in range(top_k):
        primary, fallback = (repeat, discovery) if index % 2 == 0 else (discovery, repeat)
        product_id = next(primary, None) or next(fallback, None)
        if product_id is None:
            break
        ranked.append(product_id)
    return tuple(ranked)
