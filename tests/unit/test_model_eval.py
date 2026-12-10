import pytest

from retailai.evaluation.model_eval import (
    exact_match_at_k,
    hit_rate_at_k,
    jaccard_at_k,
    precision_at_k,
    recall_at_k,
)


def test_metrics_use_unordered_predictions_and_full_target_basket() -> None:
    predicted_products = {"baloons", "matress", "plant"}
    target_products = {"baloons", "plant", "phone", "shoe"}

    assert precision_at_k(predicted_products, target_products, k=3) == pytest.approx(2 / 3)
    assert recall_at_k(predicted_products, target_products, k=3) == 0.5


def test_empty_slots_and_duplicates_do_not_inflate_metrics() -> None:
    assert precision_at_k(["baloons", "baloons"], {"baloons", "matress"}, k=4) == 0.25
    assert recall_at_k(["baloons", "baloons"], {"baloons", "matress"}, k=4) == 0.5
    assert precision_at_k([], {"baloons"}, k=4) == 0.0
    assert recall_at_k([], {"baloons"}, k=4) == 0.0


@pytest.mark.parametrize("metric", [precision_at_k, recall_at_k])
def test_metrics_reject_invalid_k_and_empty_targets(metric) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        metric(["baloons"], {"baloons"}, k=0)
    with pytest.raises(ValueError, match="target basket"):
        metric(["baloons"], set(), k=1)
    with pytest.raises(ValueError, match="exceeds k"):
        metric({"baloons", "matress"}, {"baloons"}, k=1)


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        ([], (0.0, 0.0, 0.0)),
        (["matress", "baloons"], (1.0, 1.0, 1.0)),
        (["baloons", "plant"], (1.0, 0.0, 1 / 3)),
        (["plant", "phone"], (0.0, 0.0, 0.0)),
    ],
)
def test_unordered_basket_metrics(predicted, expected) -> None:
    target = {"baloons", "matress"}
    assert (
        hit_rate_at_k(predicted, target, k=3),
        exact_match_at_k(predicted, target, k=3),
        jaccard_at_k(predicted, target, k=3),
    ) == expected
