import json
from datetime import datetime
from io import BytesIO
from unittest.mock import patch
from urllib.error import URLError

import polars as pl
from prometheus_client import CollectorRegistry

from retailai.evaluation.replay import replay_checkouts


def test_replay_scores_only_successful_http_predictions() -> None:
    anchor = datetime(2011, 10, 1, 12)
    contexts = pl.DataFrame(
        {
            "customer_id": ["1", "2", "3"],
            "anchor": [anchor] * 3,
            "products": [["tired cow", "happy cat"], ["dog"], ["tired cow"]],
        }
    )
    registry = CollectorRegistry()
    hit = {"customer_id": "1", "dataset_run_id": "test-run", "product_ids": ["happy cat", "crocodile"]}
    miss = {"customer_id": "3", "dataset_run_id": "test-run", "product_ids": ["unicorn"]}

    with patch(
        "retailai.evaluation.replay.urlopen",
        side_effect=[
            BytesIO(json.dumps(hit).encode()),
            URLError("unavailable"),
            BytesIO(json.dumps(miss).encode()),
        ],
    ) as send:
        replay_checkouts(contexts, "test-run", 2, 0, registry)

    requests = [call.args[0] for call in send.call_args_list]

    assert all(request.full_url == "http://retailai-api:8000/predict" for request in requests)
    assert [json.loads(request.data) for request in requests] == [
        {"customer_id": customer_id, "anchor_timestamp": anchor.isoformat()} for customer_id in ("1", "2", "3")
    ]
    assert registry.get_sample_value("retailai_replay_completed") == 1

    for status, count in (("total", 3), ("scored", 2), ("failed", 1)):
        assert registry.get_sample_value("retailai_replay_checkouts", {"status": status}) == count

    for metric, score in (("precision", 0.25), ("recall", 0.25), ("hit_rate", 0.5)):
        assert registry.get_sample_value("retailai_replay_basket_score", {"metric": metric}) == score
