from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from retailai.config import FeatureSettings, Settings
from retailai.data.events import build_events
from retailai.data.invoices import build_invoice_items, build_invoices
from retailai.features.clustering import FeatureClusters, Matrix
from retailai.features.customer import customer_anchor_features
from retailai.features.minilm import DIMENSIONS, cached_file
from retailai.features.pipeline import feature_snapshot, fit_feature_clusters


def test_frozen_cluster_features_round_trip(settings: Settings) -> None:
    cutoff = datetime(2011, 3, 1)
    timestamp = pl.col("invoice_completed_at")
    clean_df = pl.DataFrame(
        [
            ("A", "A1", cutoff - timedelta(days=8), "P", " Tea  Cups ", 5),
            ("A", "A2", cutoff - timedelta(days=1), "P", " Tea  Cups ", 15),
            ("B", "B1", cutoff - timedelta(days=2), "Q", "BAG", 40),
            ("C", "C1", cutoff, "R", "Later candle", 100),
            ("C", "C1", cutoff, "S", None, 200),
        ],
        schema=["customer_id", "invoice_id", "invoice_completed_at", "product_id", "description", "unit_price"],
        orient="row",
    ).with_columns(
        timestamp.alias("invoice_timestamp"),
        pl.col("unit_price").alias("line_sales"),
        pl.lit(1).alias("quantity"),
    )
    
    invoice_items_df = build_invoice_items(clean_df)
    events_df, event_items_df = build_events(build_invoices(invoice_items_df), invoice_items_df)
    
    settings = settings.model_copy(
        update={
            "features": FeatureSettings(
                clustering_enabled=True, customer_clusters_k=2, product_semantic_clusters_k=2
            ),
        }
    )
    encoded_titles: list[list[str]] = []

    def embed(names: list[str]) -> Matrix:
        encoded_titles.append(names)
        vectors = np.zeros((len(names), DIMENSIONS))
        for idx, name in enumerate(names):
            vectors[idx, ["bag", "tea cups", "later candle"].index(name)] = 1
        return vectors

    fitted = fit_feature_clusters(events_df, event_items_df, clean_df, cutoff, settings, embed)
    
    assert encoded_titles == [["bag", "tea cups"]]
    
    clusters = FeatureClusters.model_validate_json(fitted.model_dump_json())
    
    assert clusters == fitted
    assert len(clusters.customer.feature_order) == 6
    assert clusters.customer.imputation[4] == pytest.approx(np.log1p(7))
    assert clusters.product_encoder["dimensions"] == DIMENSIONS

    early = feature_snapshot(
        events_df, event_items_df, clean_df, cutoff - timedelta(hours=1), clusters=clusters, embed=embed
    )
    assert early["product_features"]["product_semantic_cluster_distance_00"].null_count() == 2
    assert len(encoded_titles) == 1

    later = feature_snapshot(
        events_df, event_items_df, clean_df, cutoff, include_anchor=True, clusters=clusters, embed=embed
    )
    assert encoded_titles[-1] == ["bag", "later candle", "tea cups"]
    products_df = later["product_features"].select(
        "product_id", pl.selectors.starts_with("product_semantic_cluster")
    )
    assert min(products_df.filter(pl.col("product_id") == "P").row(0)[1:]) == pytest.approx(0)
    assert products_df.filter(pl.col("product_id") == "S").row(0)[1:] == (None, None)
    
    anchors = events_df.select("customer_id", pl.col("event_timestamp").alias("anchor_timestamp"))
    anchor_df = customer_anchor_features(events_df, anchors, cluster_model=clusters.customer)
    col = "customer_type_cluster_distance_00"
    
    assert anchor_df[col].null_count() == 3
    assert anchor_df[col][-1] == pytest.approx(
        later["customer_features"].filter(pl.col("customer_id") == "C")[col].item()
    )


def test_minilm_offline_requires_cached_model(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Cached MiniLM"):
        cached_file(tmp_path, "tokenizer.json", offline=True)
