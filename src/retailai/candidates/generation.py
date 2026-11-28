from retailai.config import CandidateSettings
from retailai.features.history import History, Popularity


def candidate_products(history: History, popularity: Popularity, settings: CandidateSettings) -> set[str]:
    if settings.policy == "history_only":
        return set(history.frequencies)
    if settings.policy == "recent_only":
        return set(popularity.recent)
    return set(history.frequencies).union(popularity.recent)
