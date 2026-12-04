import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from retailai.artifacts.manifest import write_json
from retailai.config import configure_resources, load_settings
from retailai.contracts import Split
from retailai.data.ingestion import ingest
from retailai.data.pipeline import prepare, resolve_run
from retailai.data.supervised import export_supervised_preprocessed_data
from retailai.evaluation.reporting import evaluate_baselines
from retailai.models.baselines import Baseline
from retailai.serving.batch import predict_batch
from retailai.serving.predictor import Predictor

DEFAULT_CONFIG = Path("configs/base.yaml")


def command_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retailai")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--override", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)

    ingest_parser = commands.add_parser("ingest", help="Standardize an Excel workbook")
    ingest_parser.add_argument("--offline", action="store_true")
    prepare_parser = commands.add_parser("prepare", help="Build and publish a dataset version")
    prepare_parser.add_argument("--offline", action="store_true")
    supervised = commands.add_parser("export-supervised", help="Write labeled candidate features for one split")
    supervised.add_argument("split", choices=[split.value for split in Split])
    supervised.add_argument("--run-id")
    supervised.add_argument("--negatives-per-positive", type=int, default=5)
    validation_parser = commands.add_parser("evaluate", help="Evaluate frequency baselines on validation")
    validation_parser.add_argument("--run-id")
    test_parser = commands.add_parser(
        "evaluate-test", help="Evaluate frequency baselines on the held-out test split"
    )
    test_parser.add_argument("--run-id")
    batch_parser = commands.add_parser("predict-batch", help="Score CSV requests into a Parquet file")
    batch_parser.add_argument("requests", type=Path)
    batch_parser.add_argument("output", type=Path)
    batch_parser.add_argument("--run-id")
    batch_parser.add_argument("--top-k", type=int)
    batch_parser.add_argument("--baseline", choices=[rule.value for rule in Baseline], default="personal_recent")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = command_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args.config, args.override)
        configure_resources(settings)
        logging.basicConfig(level=settings.run.logging_level, format="%(levelname)s %(name)s %(message)s")

        if args.command == "ingest":
            ingested = ingest(settings, settings.paths.dataset_dir / "ingestion", offline=args.offline)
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
        else:
            run_path = resolve_run(settings, args.run_id)
            events_df = pl.read_parquet(run_path / "events.parquet")
            if args.command == "predict-batch":
                predict_batch(
                    Predictor.from_events(events_df, settings.candidates),
                    args.requests,
                    args.output,
                    top_k=args.top_k,
                    rule=Baseline(args.baseline),
                )
                print(args.output)
            else:
                report = evaluate_baselines(
                    events_df,
                    pl.read_parquet(run_path / "contexts.parquet"),
                    settings.candidates,
                    unlock_test=args.command == "evaluate-test",
                )
                report_path = settings.paths.artifact_dir / run_path.name / f"{report['split']}_baselines.json"
                write_json(report_path, {"dataset_run_id": run_path.name, **report})
                print(report_path)
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        parser.exit(1, f"retailai: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
