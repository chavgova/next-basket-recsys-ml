import json
import os
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest
from pydantic import ValidationError

from retailai.artifacts.manifest import atomic_output, read_json, sha256, write_json, write_parquet
from retailai.config import CandidateSettings, Settings, Temporal, configure_resources, load_settings, read_yaml
from retailai.data.pipeline import prepare, resolve_run, smoke_sample


def test_yaml_override_and_relative_paths(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = tmp_path / "configs"
    configs.mkdir()
    base = configs / "base.yaml"
    base.write_text(json.dumps(settings.model_dump(mode="json")))
    override = configs / "testing.yaml"
    override.write_text("paths:\n  dataset_dir: synthetic\nrun:\n  mode: smoke\n  polars_threads: 1\n")
    config = load_settings(base, override)
    assert config.temporal == settings.temporal
    assert config.paths.dataset_dir == tmp_path / "synthetic"
    assert config.paths.workbook == settings.paths.workbook
    assert config.run.mode == "smoke"
    monkeypatch.delenv("POLARS_MAX_THREADS", raising=False)
    configure_resources(config)
    assert os.environ["POLARS_MAX_THREADS"] == "1"
    override.write_text("- invalid\n")
    with pytest.raises(ValueError, match="mapping"):
        read_yaml(override)
    override.write_text("run:\n  extra: true\n")
    with pytest.raises(ValidationError, match="Extra inputs"):
        load_settings(base, override)


@pytest.mark.parametrize(
    "field",
    [
        "num_favourite_categories_per_customer",
        "num_candidates_per_category",
        "num_popular_candidates_per_customer",
    ],
)
def test_candidate_settings_reject_negative_limits(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        CandidateSettings.model_validate({field: -1})


@pytest.mark.parametrize("top_k", [(), (1, 1), (3, 1), (0,), (101,)])
def test_bad_ranking_cutoffs(top_k: tuple[int, ...]) -> None:
    with pytest.raises(ValidationError, match="top_k"):
        CandidateSettings(top_k=top_k)


def test_cutoffs_require_order_and_naive_workbook_time(settings: Settings) -> None:
    temporal = settings.temporal.model_dump(mode="json")
    with pytest.raises(ValidationError, match="precede"):
        Temporal.model_validate({**temporal, "train_cutoff": "2011-10-01T00:00:00"})
    with pytest.raises(ValidationError, match="naive"):
        Temporal.model_validate({**temporal, "train_cutoff": "2011-01-01T00:00:00Z"})


def test_artifact_writes_replace_only_on_success(tmp_path: Path) -> None:
    artifact = tmp_path / "artifacts" / "file.json"
    write_json(artifact, {"value": 1})
    checksum = sha256(artifact)
    with pytest.raises(RuntimeError), atomic_output(artifact) as temporary:
        temporary.write_text("unfinished")
        raise RuntimeError("simulated interruption")
    assert sha256(artifact) == checksum
    assert read_json(artifact) == {"value": 1}
    assert list(artifact.parent.iterdir()) == [artifact]
    write_json(artifact, [1])
    with pytest.raises(ValueError, match="JSON object"):
        read_json(artifact)
    table_df = pl.DataFrame({"customers": ["001", "002"]})
    write_parquet(tmp_path / "artifact.parquet", table_df)
    assert pl.read_parquet(tmp_path / "artifact.parquet").equals(table_df)


def test_run_resolution_rejects_invalid_id_and_cutoffs(settings: Settings) -> None:
    with pytest.raises(ValueError, match="Invalid dataset run identifier"):
        resolve_run(settings, "../outside")
    run_id = "a" * 32
    path = settings.paths.dataset_dir / "runs" / run_id / "manifest.json"
    write_json(path, {"schema_version": 99, "run_id": run_id})
    with pytest.raises(ValueError, match="manifest"):
        resolve_run(settings, run_id)
    write_json(path, {"schema_version": 1, "run_id": run_id, "temporal": {}})
    with pytest.raises(ValueError, match="temporal settings"):
        resolve_run(settings, run_id)


def test_smoke_sampling_preserves_selected_customer_sequences() -> None:
    frame = pl.DataFrame({"customer_id": ["a", "b", "c", "a", "b", "c"], "event": [1, 1, 1, 2, 2, 2]})
    sample = smoke_sample(frame, customers=2, seed=5)
    assert sample.height == 4
    assert sample["customer_id"].n_unique() == 2
    assert sample.equals(smoke_sample(frame, customers=2, seed=5))


def test_prepare_failure_keeps_previous_dataset(settings: Settings, fixture_workbook: Path) -> None:
    assert fixture_workbook == settings.paths.workbook
    published_path = prepare(settings, offline=True)
    assert resolve_run(settings) == published_path
    with (
        patch("retailai.data.pipeline.feature_snapshot", side_effect=RuntimeError("interrupted snapshot")),
        pytest.raises(RuntimeError, match="interrupted snapshot"),
    ):
        prepare(settings, offline=True)
    assert resolve_run(settings) == published_path
    assert list(published_path.parent.iterdir()) == [published_path]
