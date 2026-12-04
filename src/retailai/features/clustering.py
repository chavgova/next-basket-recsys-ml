from collections.abc import Callable
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import BaseModel

Matrix = NDArray[np.float64]
Embedder = Callable[[list[str]], Matrix]


class ClusterTransform(BaseModel):
    fitted_until: datetime
    seed: int
    k: int
    feature_order: tuple[str, ...]
    log1p_features: tuple[str, ...]
    imputation: tuple[float, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    centroids: tuple[tuple[float, ...], ...]
    normalization: str
    n_init: int = 10
    algorithm: str = "lloyd"
    init: str = "k-means++"
    max_iter: int = 300
    tol: float = 1e-4

    def transform(self, values: Matrix, eligible: NDArray[np.bool_], prefix: str) -> list[pl.Series]:
        scaled = (np.where(np.isnan(values[eligible]), self.imputation, values[eligible]) - self.mean) / self.scale
        centers = np.asarray(self.centroids)
        squared = (
            np.square(scaled).sum(axis=1, keepdims=True) + np.square(centers).sum(axis=1) - 2 * scaled @ centers.T
        )
        distances = np.full((len(values), self.k), np.nan)
        distances[eligible] = np.sqrt(np.maximum(squared, 0))
        return [
            pl.Series(f"{prefix}_distance_{idx:02d}", distances[:, idx], nan_to_null=True) for idx in range(self.k)
        ]


class FeatureClusters(BaseModel):
    customer: ClusterTransform
    product: ClusterTransform
    customer_window_days: int
    product_encoder: dict[str, Any]
    schema_version: int = 1


def fit_clusters(
    values: Matrix,
    *,
    k: int,
    seed: int,
    fitted_until: datetime,
    feature_order: tuple[str, ...],
    log1p_features: tuple[str, ...] = (),
    standardize: bool = False,
    threads: int = 4,
) -> ClusterTransform:
    from sklearn.cluster import KMeans  # type: ignore[import-untyped]
    from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

    if len(values) < k:
        raise ValueError(f"Kmeans needs at least {k} samples, got {len(values)}")
    medians = np.array([np.median(col[~np.isnan(col)]) if np.isfinite(col).any() else 0 for col in values.T])
    filled = np.where(np.isnan(values), medians, values)
    mean = filled.mean(axis=0) if standardize else np.zeros(values.shape[1])
    scale = filled.std(axis=0) if standardize else np.ones(values.shape[1])
    scale[scale == 0] = 1
    if len(np.unique(filled, axis=0)) < k:
        raise ValueError(f"Kmeans needs at least {k} samples")
    with threadpool_limits(limits=threads):
        model = KMeans(
            n_clusters=k,
            random_state=seed,
            n_init=10,
            algorithm="lloyd",
            init="k-means++",
            max_iter=300,
            tol=1e-4,
        ).fit((filled - mean) / scale)
    return ClusterTransform(
        fitted_until=fitted_until,
        seed=seed,
        k=k,
        feature_order=feature_order,
        log1p_features=log1p_features,
        imputation=tuple(medians),
        mean=tuple(mean),
        scale=tuple(scale),
        centroids=tuple(map(tuple, model.cluster_centers_)),
        normalization="standardized" if standardize else "l2",
    )


def customer_matrix(frame: pl.DataFrame, order: tuple[str, ...], log_features: tuple[str, ...]) -> Matrix:
    values: Matrix = frame.select(order).to_numpy().astype(np.float64, copy=True)
    for idx, feature in enumerate(order):
        if feature in log_features:
            values[:, idx] = np.log1p(values[:, idx])
    return values
