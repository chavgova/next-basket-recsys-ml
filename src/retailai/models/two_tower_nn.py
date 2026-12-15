import logging
from pathlib import Path
from pickle import UnpicklingError
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import polars as pl
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch import Tensor, nn
from torch.nn.functional import cosine_similarity

from retailai.artifacts.manifest import read_json, write_json
from retailai.config import Settings, TwoTowerNN
from retailai.contracts import Split
from retailai.data.pipeline import resolve_run
from retailai.data.supervised import CONTEXT_KEY, supervised_pair_shards
from retailai.evaluation.model_eval import match_baskets, recall_at_k, select_baskets
from retailai.features.customer import CUSTOMER_FEATURES

LOGGER = logging.getLogger(__name__)
USER_COLUMNS = (*CUSTOMER_FEATURES, "anchor_month", "anchor_weekday", "anchor_hour")


def _tower(input_dim: int, widths: list[int], embedding_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []

    for width in widths:
        layers.extend((nn.Linear(input_dim, width), nn.ReLU()))
        input_dim = width

    layers.append(nn.Linear(input_dim, embedding_dim))
    return nn.Sequential(*layers)


class TwoTowerNet(nn.Module):
    def __init__(self, config: TwoTowerNN, user_width: int, product_width: int) -> None:
        super().__init__()
        self.user_width = user_width
        self.user_tower = _tower(user_width, config.user_layers_dimensions, config.user_embedding_dim)
        self.product_tower = _tower(product_width, config.product_layers_dimensions, config.product_embedding_dim)

    def forward(self, features: Tensor) -> Tensor:
        user = self.user_tower(features[:, : self.user_width])
        product = self.product_tower(features[:, self.user_width :])
        return cosine_similarity(user, product, dim=1).clamp(-1, 1)


def _feature_tensor(rows: pl.DataFrame, columns: list[str]) -> Tensor:
    values = rows.select(pl.col(columns).cast(pl.Float32)).to_numpy(order="c", writable=True)
    # Zero for missing or non-finite features, in place before sharing with Torch
    np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.from_numpy(values)


def _contrastive_losses(scores: Tensor, labels: Tensor, margin: float) -> Tensor:
    positive_loss = (1 - scores).square()
    negative_loss = (scores - margin).clamp_min(0).square()
    return torch.where(labels, positive_loss, negative_loss)


def _run_epoch(
    model: TwoTowerNet,
    features: Tensor,
    targets: Tensor,
    config: TwoTowerNN,
    positive_rows: int,
    optimizer: torch.optim.Optimizer | None = None,
    generator: torch.Generator | None = None,
    scores_out: Tensor | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    true_positives = 0
    true_negatives = 0
    total_rows = len(targets)
    negative_rows = total_rows - positive_rows
    has_both_classes = positive_rows > 0 and negative_rows > 0
    positive_weight = 1.0
    negative_weight = 1.0
    if has_both_classes:
        # Equal total loss weight for positives and negatives across the split
        positive_weight = total_rows / (2 * positive_rows)
        negative_weight = total_rows / (2 * negative_rows)

    # Midpoint for pair accuracy, separate from top-K basket selection
    threshold = (1 + config.margin) / 2
    if training:
        order = torch.randperm(total_rows, generator=generator)
    else:
        order = torch.arange(total_rows)

    with torch.set_grad_enabled(training):
        for start in range(0, total_rows, config.batch_size):
            indices = order[start : start + config.batch_size]
            labels = targets[indices]
            scores = model(features[indices])
            if scores_out is not None:
                scores_out[indices] = scores

            weights = torch.where(labels, positive_weight, negative_weight)
            pair_losses = _contrastive_losses(scores, labels, config.margin)
            loss = (pair_losses * weights).mean()

            if optimizer is not None:
                optimizer.zero_grad()
                torch.autograd.backward(loss)
                optimizer.step()

            loss_sum += float(loss.detach()) * len(labels)
            predicted_positive = scores >= threshold
            true_positives += int((predicted_positive & labels).sum())
            true_negatives += int((~predicted_positive & ~labels).sum())

    accuracy = (true_positives + true_negatives) / total_rows
    positive_recall = true_positives / positive_rows if positive_rows else 0.0
    balanced_accuracy = accuracy
    if has_both_classes:
        negative_recall = true_negatives / negative_rows
        balanced_accuracy = (positive_recall + negative_recall) / 2

    return {
        "loss": loss_sum / total_rows,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "positive_recall": positive_recall,
    }


def _plot_history(history: list[dict[str, int | float]], path: Path) -> None:
    figure = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(figure)  # PNG output on headless workers

    panels = (("loss", "Balanced contrastive loss"), ("balanced_accuracy", "Balanced pair accuracy"))
    for index, (metric, label) in enumerate(panels, 1):
        axis = figure.add_subplot(1, 2, index)

        for split in ("train", "validation"):
            axis.plot(
                [row["epoch"] for row in history],
                [row[f"{split}_{metric}"] for row in history],
                marker=".",
                label=split.capitalize(),
            )
        axis.set(xlabel="Epoch", ylabel=label)
        axis.legend()

    figure.savefig(path, dpi=150)


def train_twotower(settings: Settings, run_id: str) -> Path:
    run = resolve_run(settings, run_id)
    supervised = settings.paths.artifact_dir / run.name / "supervised"
    train_dir, validation_dir = supervised / "train", supervised / "validation"
    train_export = read_json(train_dir / "manifest.json")
    validation_export = read_json(validation_dir / "manifest.json")

    for split, export in ((Split.TRAIN, train_export), (Split.VALIDATION, validation_export)):
        if export["dataset_run_id"] != run.name or export["split"] != split.value:
            raise ValueError(f"Expected the {split.value} export for this dataset run")

    if any(train_export[key] != validation_export[key] for key in ("feature_schema", "candidate_settings")):
        raise ValueError("Train and validation exports must use the same features and candidate settings")
    train_shards = supervised_pair_shards(train_dir, train_export["rows"])
    validation_shards = supervised_pair_shards(validation_dir, validation_export["rows"])

    feature_schema = train_export["feature_schema"]
    feature_names = [field["name"] for field in feature_schema]
    user_columns = [
        name
        for name in feature_names
        if name in USER_COLUMNS or name.startswith("customer_type_cluster_distance_")
    ]
    # Candidate-side inputs include product attributes and customer–SKU history.
    user_feature_names = set(user_columns)
    product_columns = [name for name in feature_names if name not in user_feature_names]

    if not user_columns or not product_columns:
        raise ValueError("Two-tower training requires both customer and candidate features")

    columns = user_columns + product_columns
    config = settings.twotowernn

    manifest = {
        "model_type": "TwoTowerNN",
        "loss": "balanced_squared_cosine_margin",
        "batch_order": "tensor_shuffle",
        "checkpoint_metric": "validation_recall_at_k",
        "dataset_run_id": run.name,
        "feature_schema": feature_schema,
        "feature_columns": columns,
        "user_columns": user_columns,
        "product_columns": product_columns,
        "candidate_settings": train_export["candidate_settings"],
        "top_k": config.top_k,
        "params": config.model_dump(mode="json"),
        "seed": settings.run.seed,
    }
    output = supervised.parent / "models" / "two_tower_nn"
    if output.exists():
        existing = read_json(output / "manifest.json")
        if all(existing.get(key) == value for key, value in manifest.items()) and all(
            (output / name).is_file() for name in ("model.pt", "training_history.json", "training_curves.png")
        ):
            return output

        raise FileExistsError(f"Different or incomplete model bundle at {output}")

    torch.manual_seed(settings.run.seed)
    # One Torch thread to avoid parallel overhead on small batches
    torch.set_num_threads(1)
    # Independent RNG for reproducible batch order
    generator = torch.Generator().manual_seed(settings.run.seed)

    train = pl.scan_parquet(train_shards).select(*columns, "label").collect()
    validation = pl.scan_parquet(validation_shards).select(*CONTEXT_KEY, "product_id", *columns, "label").collect()
    validation_keys = validation.select(*CONTEXT_KEY, "product_id")
    validation_contexts = pl.read_parquet(
        validation_dir / "contexts.parquet", columns=[*CONTEXT_KEY, "target_product_ids"]
    )
    train_positives = int(train["label"].sum())
    validation_positives = int(validation["label"].sum())
    train_features = _feature_tensor(train, columns)
    validation_features = _feature_tensor(validation, columns)
    train_targets = torch.from_numpy(train["label"].to_numpy(writable=True)).bool()
    validation_targets = torch.from_numpy(validation["label"].to_numpy(writable=True)).bool()

    del train, validation  # Release the source frames before training

    # Per-feature training statistics, reused for validation and serving
    scale, mean = torch.std_mean(train_features, dim=0, correction=0)
    scale[scale == 0] = 1.0  # Avoid division by zero for constant features
    train_features.sub_(mean).div_(scale)
    validation_features.sub_(mean).div_(scale)

    model = TwoTowerNet(config, len(user_columns), len(product_columns))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.max_learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    history: list[dict[str, int | float]] = []
    validation_scores = torch.empty(len(validation_targets), dtype=torch.float32)
    best_recall = -1.0
    best_epoch = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".pending-") as directory:
        staging = Path(directory)
        for epoch in range(1, config.epochs + 1):
            train_metrics = _run_epoch(
                model, train_features, train_targets, config, train_positives, optimizer, generator
            )
            val_metrics = _run_epoch(
                model,
                validation_features,
                validation_targets,
                config,
                validation_positives,
                scores_out=validation_scores,
            )
            scored_pairs = validation_keys.with_columns(pl.Series("score", validation_scores.numpy()))
            predictions = select_baskets(scored_pairs, config.top_k)
            baskets = match_baskets(validation_contexts, predictions)
            basket_recall = fmean(recall_at_k(predicted, target, config.top_k) for predicted, target in baskets)
            if basket_recall > best_recall:
                # One checkpoint, with ties keeping the earlier epoch
                best_recall = basket_recall
                best_epoch = epoch
                torch.save(model.state_dict(), staging / "model.pt")
            history.append(
                {
                    "epoch": epoch,
                    "learning_rate": float(scheduler.get_last_lr()[0]),
                    **{f"train_{key}": value for key, value in train_metrics.items()},
                    **{f"validation_{key}": value for key, value in val_metrics.items()},
                    "validation_recall_at_k": basket_recall,
                }
            )
            LOGGER.info(
                "Epoch %d/%d | train loss %.4f, balanced accuracy %.4f | "
                "validation loss %.4f, balanced accuracy %.4f, recall@%d %.4f | best epoch %d",
                epoch,
                config.epochs,
                train_metrics["loss"],
                train_metrics["balanced_accuracy"],
                val_metrics["loss"],
                val_metrics["balanced_accuracy"],
                config.top_k,
                basket_recall,
                best_epoch,
            )
            scheduler.step()

        write_json(
            staging / "manifest.json",
            {**manifest, "best_epoch": best_epoch, "feature_mean": mean.tolist(), "feature_scale": scale.tolist()},
        )
        write_json(staging / "training_history.json", history)
        _plot_history(history, staging / "training_curves.png")
        staging.rename(output)

    return output


def load_two_tower(bundle: Path, manifest: dict[str, Any], *, threads: int) -> TwoTowerNet:
    torch.set_num_threads(threads)
    model = TwoTowerNet(
        TwoTowerNN.model_validate(manifest["params"]),
        len(manifest["user_columns"]),
        len(manifest["product_columns"]),
    )
    try:
        model.load_state_dict(torch.load(bundle / "model.pt", map_location="cpu", weights_only=True))
    except (RuntimeError, UnpicklingError) as error:
        raise ValueError(f"Unable to load two-tower weights from {bundle}") from error

    model.eval()
    return model


def score_two_tower(model: TwoTowerNet, pairs: pl.DataFrame, manifest: dict[str, Any]) -> pl.Series:
    mean = torch.tensor(manifest["feature_mean"], dtype=torch.float32)
    scale = torch.tensor(manifest["feature_scale"], dtype=torch.float32)
    features = _feature_tensor(pairs, manifest["feature_columns"]).sub_(mean).div_(scale)

    with torch.inference_mode():
        scores = model(features)

    return pl.Series("score", scores.numpy())
