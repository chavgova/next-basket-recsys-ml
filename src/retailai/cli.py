import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import polars as pl
from xgboost.core import XGBoostError

from retailai.artifacts.tracking import track_model
from retailai.config import configure_resources, load_settings
from retailai.contracts import Split
from retailai.data.ingestion import ingest
from retailai.data.pipeline import prepare, resolve_run
from retailai.data.supervised import export_supervised_preprocessed_data
from retailai.evaluation.model_eval import evaluate_model
from retailai.features.history import EventIndex
from retailai.models.xgboost_model import train_xgboost
from retailai.serving.batch import predict_batch
from retailai.serving.model import load_model_predictor
from retailai.serving.predictor import BasketClassifier, Predictor

DEFAULT_CONFIG = Path("configs/base.yaml")


def command_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retailai")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--override", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("ingest", help="Standardize local Excel workbook")
    prepare_parser = commands.add_parser("prepare", help="Build and publish a dataset version")
    prepare_parser.add_argument("--offline", action="store_true", help="Use cached MiniLM files")
    supervised = commands.add_parser("export-supervised", help="Write labeled candidate features for one split")
    supervised.add_argument("split", choices=[split.value for split in Split])
    supervised.add_argument("--run-id")
    supervised.add_argument("--negatives-per-positive", type=int, default=5)
    train_parser = commands.add_parser(
        "train", aliases=["train-xgboost"], help="Train and save the configured model"
    )
    train_parser.add_argument("--run-id", required=True)
    evaluate_parser = commands.add_parser("evaluate", help="Evaluate a saved model on exported baskets")
    evaluate_parser.add_argument("--model-dir", type=Path, required=True)
    evaluate_parser.add_argument("--split", choices=[Split.VALIDATION, Split.TEST], default=Split.VALIDATION)
    batch_parser = commands.add_parser("predict-batch", help="Score CSV requests into a Parquet file")
    batch_parser.add_argument("requests", type=Path)
    batch_parser.add_argument("output", type=Path)
    batch_parser.add_argument("--run-id")
    batch_parser.add_argument("--model-dir", type=Path)
    return parser


def main(argv: Sequence[str] | None = None, *, classify: BasketClassifier | None = None) -> int:
    parser = command_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args.config, args.override)
        configure_resources(settings)
        logging.basicConfig(level=settings.run.logging_level, format="%(levelname)s %(name)s %(message)s")

        if args.command == "ingest":
            ingested = ingest(settings, settings.paths.dataset_dir / "ingestion")
            print(json.dumps(ingested.manifest))
        elif args.command == "prepare":
            print(prepare(settings, offline=args.offline).name)
        elif args.command == "export-supervised":
            print(
                export_supervised_preprocessed_data(
                    settings,
                    Split(args.split),
                    run_id=args.run_id,
                    negatives_per_positive=args.negatives_per_positive,
                )
            )
        elif args.command in ("train", "train-xgboost"):
            if args.command == "train-xgboost" or settings.model_type == "XGBoost":
                bundle = train_xgboost(settings, args.run_id)
            else:
                from retailai.models.two_tower_nn import train_twotower

                bundle = train_twotower(settings, args.run_id)
            track_model(bundle)
            print(bundle)

        elif args.command == "evaluate":
            report = evaluate_model(settings, args.model_dir, Split(args.split))
            track_model(args.model_dir, report)
            print(report)

        else:
            prediction_bundle = args.model_dir or settings.paths.model_dir
            if prediction_bundle is not None:
                _, predictor = load_model_predictor(settings, prediction_bundle, expected_run_id=args.run_id)
            elif classify is not None:
                run_path = resolve_run(settings, args.run_id)
                index = EventIndex(
                    pl.read_parquet(run_path / "events.parquet"),
                    window_days=settings.candidates.popularity_window_days,
                )
                predictor = Predictor(index, classify)
            else:
                raise ValueError("No classifier is configured for batch prediction")
            predict_batch(predictor, args.requests, args.output)
            print(args.output)

    except (OSError, ValueError, pl.exceptions.PolarsError, XGBoostError) as error:
        parser.exit(1, f"retailai: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
