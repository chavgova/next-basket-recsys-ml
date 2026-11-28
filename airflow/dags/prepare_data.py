import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, task


def run_retailai(*arguments: str) -> str:
    project_root = Path(os.environ.get("RETAILAI_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
    cli = os.environ.get("RETAILAI_CLI", "retailai")
    command = [cli]
    for env_var, option in (("RETAILAI_CONFIG", "--config"), ("RETAILAI_OVERRIDE", "--override")):
        if value := os.environ.get(env_var):
            command.extend((option, value))
    result = subprocess.run(
        [*command, *arguments], cwd=project_root, stdout=subprocess.PIPE, check=True, text=True
    )
    return result.stdout.strip()


@dag(
    dag_id="retailai_prepare_data",
    schedule=None,
    start_date=datetime(2025, 1, 1, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=15)},
    tags=["retailai"],
)
def prepare_data() -> None:
    @task
    def prepare_dataset() -> str:
        return (
            run_retailai("prepare", "--offline")
            if os.environ.get("RETAILAI_OFFLINE") == "1"
            else run_retailai("prepare")
        )

    @task
    def validate_baselines(dataset_run_id: str) -> str:
        return run_retailai("evaluate", "--run-id", dataset_run_id)

    validate_baselines(prepare_dataset())


prepare_data_dag = prepare_data()
