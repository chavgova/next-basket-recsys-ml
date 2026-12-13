from datetime import datetime, timedelta

import polars as pl
import pytest

from retailai.data.events import build_events
from retailai.data.invoices import build_invoice_items, build_invoices
from retailai.features.customer import customer_anchor_features
from retailai.features.pipeline import feature_snapshot


def test_point_in_time_features_respect_checkout_and_reference_cutoffs() -> None:
    anchor = datetime(2021, 3, 31, 12)
    clean_df = (
        pl.DataFrame(
            [
                ("thing", "A1", anchor - timedelta(days=91), "P", 1),
                ("thing", "A2", anchor - timedelta(days=90), "P", 2),
                ("thing", "A2", anchor - timedelta(days=90), "Q", 3),
                ("thing", "A3", anchor - timedelta(days=4), "R", 4),
                ("thing", "A4", anchor - timedelta(days=1.5), "Q", 5),
                ("thing", "A5", anchor, "P", 6),
                ("thing", "A6", anchor, "P", 7),
                ("thing", "A6", anchor, "Q", 8),
                ("something", "Z", anchor, "P", 9),
                ("thing", "A7", anchor + timedelta(minutes=1), "P", 99),
            ],
            schema=["customer_id", "invoice_id", "invoice_completed_at", "product_id", "unit_price"],
            orient="row",
        )
        .with_columns(
            pl.when(pl.col("invoice_id") == "A7")
            .then(pl.lit(anchor - timedelta(minutes=1)))
            .otherwise(pl.col("invoice_completed_at"))
            .alias("invoice_timestamp"),
            pl.col("unit_price").alias("line_sales"),
            pl.lit(1).alias("quantity"),
            pl.col("product_id").alias("description"),
        )
        .reverse()
    )
    invoice_items_df = build_invoice_items(clean_df)
    events_df, event_items_df = build_events(build_invoices(invoice_items_df), invoice_items_df)
    candidate_pairs_df = pl.DataFrame(
        {"customer_id": ["thing", "thing", "thing", "thing", "something"], "product_id": ["P", "Q", "R", "Z", "P"]}
    )
    snapshot = feature_snapshot(
        events_df,
        event_items_df,
        clean_df,
        anchor,
        include_anchor=True,
        candidate_pairs_df=candidate_pairs_df,
    )
    customer = snapshot["customer_features"].filter(pl.col("customer_id") == "thing").row(0, named=True)
    assert customer["history_event_count"] == 5
    assert customer["customer_tenure_days"] == 91
    assert customer["customer_total_spend"] == 36
    assert customer["customer_mean_event_value"] == pytest.approx(36 / 5)
    assert customer["customer_mean_basket_size"] == pytest.approx(7 / 5)
    assert customer["customer_unique_skus"] == 3
    assert customer["customer_repeat_ratio"] == pytest.approx(4 / 7)
    assert customer["customer_mean_gap_days"] == pytest.approx(91 / 4)
    assert customer["customer_median_gap_days"] == 2
    assert customer["cadence_available"]
    assert snapshot["customer_features"].filter(pl.col("customer_id") == "something").select(
        "customer_mean_gap_days",
        "customer_median_gap_days",
        "cadence_available",
    ).row(0) == (None, None, False)

    product = snapshot["product_features"].filter(pl.col("product_id") == "P").row(0, named=True)
    assert product["product_event_count"] == 4
    assert product["product_event_count_90d"] == 3
    assert product["product_unique_customers"] == 2
    assert product["product_age_days"] == 91
    assert product["product_last_price"] == 9

    pairs = {
        row["product_id"]: row
        for row in snapshot["interaction_features"].filter(pl.col("customer_id") == "thing").iter_rows(named=True)
    }
    assert pairs["P"]["purchased_before"]
    assert pairs["P"]["customer_product_event_count"] == 3
    assert pairs["P"]["customer_product_frequency"] == pytest.approx(3 / 5)
    assert pairs["P"]["customer_product_recency_days"] == 0
    assert pairs["P"]["product_in_last_event"]
    assert pairs["P"]["customer_product_count_last_3"] == 1
    assert pairs["P"]["customer_product_mean_reorder_days"] == pytest.approx(91 / 2)
    assert pairs["P"]["reorder_interval_available"]
    assert pairs["Q"]["customer_product_count_last_3"] == 2
    assert pairs["R"]["customer_product_recency_days"] == 4
    assert not pairs["R"]["reorder_interval_available"]
    assert not pairs["Z"]["purchased_before"]
    assert not pairs["Z"]["product_in_last_event"]
    assert pairs["Z"]["customer_product_event_count"] == 0
    assert pairs["Z"]["customer_product_frequency"] == 0
    assert pairs["Z"]["customer_product_recency_days"] is None
    assert pairs["Z"]["customer_product_mean_reorder_days"] is None

    temporal_columns = ("anchor_month", "anchor_weekday", "anchor_hour")
    assert snapshot["temporal_features"].select(*temporal_columns).row(0) == (3, 3, 12)
    anchors_df = pl.DataFrame(
        {"customer_id": ["thing", "thing"], "anchor_timestamp": [anchor - timedelta(days=4), anchor]}
    )
    anchor_features_df = customer_anchor_features(events_df, anchors_df)
    assert anchor_features_df["history_event_count"].to_list() == [3, 5]
    assert anchor_features_df["customer_unique_skus"].to_list() == [3, 3]
    assert anchor_features_df.select(*temporal_columns).row(1) == (3, 3, 12)

    reference = feature_snapshot(events_df, event_items_df, clean_df, anchor)
    assert reference["customer_features"]["history_event_count"].to_list() == [4]
    assert reference["customer_features"]["customer_tenure_days"].item() == 89.5
    assert reference["product_features"].filter(pl.col("product_id") == "P").select(
        "product_event_count_90d",
        "product_last_price",
    ).row(0) == (1, 2)
