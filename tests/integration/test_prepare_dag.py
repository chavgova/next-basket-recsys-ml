import runpy
import subprocess
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import pytest

DAG_PATH = Path(__file__).resolve().parents[2] / "airflow" / "dags" / "prepare_data_and_train.py"


@pytest.mark.parametrize(
    ("offline", "override"),
    [
        (False, None),
        (True, None),
        (False, "configs/development.yaml"),
    ],
)
def test_dag_commands_use_the_prepared_run(monkeypatch, offline, override) -> None:
    monkeypatch.delenv("RETAILAI_CLI", raising=False)
    monkeypatch.delenv("RETAILAI_PROJECT_ROOT", raising=False)
    monkeypatch.setenv("RETAILAI_OFFLINE", "1" if offline else "0")
    monkeypatch.delenv("RETAILAI_CONFIG", raising=False)
    monkeypatch.delenv("RETAILAI_OVERRIDE", raising=False)
    if override is not None:
        monkeypatch.setenv("RETAILAI_OVERRIDE", override)
        monkeypatch.setenv("RETAILAI_CLI", "retailai-test")

    # Run task bodies in order without an Airflow scheduler.
    sdk = ModuleType("airflow.sdk")
    sdk.dag = lambda **kwargs: lambda function: function
    dependencies = []

    class TaskOutput(str):
        def __rshift__(self, other):
            dependencies.append((self, other))

    def decorate_task(function):
        task = Mock(side_effect=lambda *args: TaskOutput(function(*args)))
        task.override = Mock(return_value=task)
        return task

    sdk.task = decorate_task
    with (
        patch.dict("sys.modules", {"airflow.sdk": sdk}),
        patch(
            "subprocess.run",
            side_effect=[
                subprocess.CompletedProcess([], 0, stdout="prepared-id\n"),
                subprocess.CompletedProcess([], 0, stdout="train\n"),
                subprocess.CompletedProcess([], 0, stdout="validation\n"),
                subprocess.CompletedProcess([], 0, stdout="model-bundle\n"),
            ],
        ) as process,
    ):
        runpy.run_path(str(DAG_PATH))

    cli = str(DAG_PATH.parents[2] / ".retailai" / "bin" / "retailai")
    prefix = ["retailai-test", "--override", override] if override else [cli]
    assert [call.args[0] for call in process.call_args_list] == [
        [*prefix, "prepare", *(["--offline"] if offline else [])],
        [*prefix, "export-supervised", "train", "--run-id", "prepared-id"],
        [*prefix, "export-supervised", "validation", "--run-id", "prepared-id"],
        [*prefix, "train", "--run-id", "prepared-id"],
    ]
    assert dependencies == [("train", "model-bundle")]
