from dataclasses import dataclass
from math import log2


@dataclass(frozen=True)
class RankingMetrics:
    recall: float
    precision: float
    ndcg: float
    ap_at_k: float
    repeat_recall: float | None
    discovery_recall: float | None


def ranking_metrics(ranking: tuple[str, ...], actual: set[str], seen: set[str], k: int) -> RankingMetrics:
    if k < 1 or not actual:
        raise ValueError("Ranking metrics require a positive K and a nonempty target")
    
    top = ranking[:k]
    
    if len(top) != len(set(top)):
        raise ValueError("Ranked products must be unique")
    
    target_repeat = actual & seen
    target_discovery = actual - seen
    hits = 0
    average_precision_sum = dcg = 0.0
    
    for rank, product_id in enumerate(top, start=1):
        if product_id in actual:
            hits += 1
            average_precision_sum += hits / rank
            dcg += 1 / log2(rank + 1)
    
    best_possible_hits = min(k, len(actual))
    ideal_dcg = sum(1 / log2(rank + 1) for rank in range(1, best_possible_hits + 1))
    
    return RankingMetrics(
        recall=hits / len(actual),
        precision=hits / k,
        ndcg=dcg / ideal_dcg,
        ap_at_k=average_precision_sum / best_possible_hits,
        repeat_recall=len(target_repeat.intersection(top)) / len(target_repeat) if target_repeat else None,
        discovery_recall=len(target_discovery.intersection(top)) / len(target_discovery) if target_discovery else None,
    )
