import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, task


def run_retailai(*arguments: str) -> str:
    project_root = Path(os.environ.get("RETAILAI_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
    cli = os.environ.get("RETAILAI_CLI", str(project_root / ".retailai" / "bin" / "retailai"))
    command = [cli]
    for env_var, option in (("RETAILAI_CONFIG", "--config"), ("RETAILAI_OVERRIDE", "--override")):
        if value := os.environ.get(env_var):
            command.extend((option, value))
    result = subprocess.run(
        [*command, *arguments], cwd=project_root, stdout=subprocess.PIPE, check=True, text=True
    )
    return result.stdout.strip()


@dag(
    dag_id="prep_train_eval",
    schedule=None,
    start_date=datetime(2025, 1, 1, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=15)},
    tags=["retailai"],
)
def prep_train_eval() -> None:
    @task
    def prepare_dataset() -> str:
        return (
            run_retailai("prepare", "--offline")
            if os.environ.get("RETAILAI_OFFLINE") == "1"
            else run_retailai("prepare")
        )

    @task
    def export_split(dataset_run_id: str, split: str) -> str:
        return run_retailai("export-supervised", split, "--run-id", dataset_run_id)

    @task
    def train_model(dataset_run_id: str) -> str:
        return run_retailai("train", "--run-id", dataset_run_id)

    @task
    def evaluate_model(model_dir: str) -> str:
        return run_retailai("evaluate", "--model-dir", model_dir)

    dataset_run_id = prepare_dataset()
    train_export = export_split.override(task_id="export_train")(dataset_run_id, "train")
    validation_export = export_split.override(task_id="export_validation")(dataset_run_id, "validation")
    model_dir = train_model(dataset_run_id)
    train_export >> model_dir
    validation_export >> model_dir
    evaluate_model(model_dir)


prep_train_eval_dag = prep_train_eval()
