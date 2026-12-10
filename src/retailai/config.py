import os
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SettingsModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class XGBoostConfig(SettingsModel):
    n_estimators: int = Field(default=100, gt=0)
    max_depth: int = Field(default=7, gt=0)
    learning_rate: float = Field(default=0.2, gt=0, le=1)
    top_k: int = Field(default=10, gt=0)


class Paths(SettingsModel):
    workbook: Path
    dataset_dir: Path
    artifact_dir: Path


class Temporal(SettingsModel):
    train_cutoff: datetime
    selection_cutoff: datetime
    feature_reference_days: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_cutoffs(self) -> Self:
        if any(cutoff.tzinfo is not None for cutoff in (self.train_cutoff, self.selection_cutoff)):
            raise ValueError("Cutoffs must use naive workbook wall time")
        if self.train_cutoff >= self.selection_cutoff:
            raise ValueError("train_cutoff must precede selection_cutoff")
        return self


class CandidateSettings(SettingsModel):
    popularity_window_days: int = Field(default=90, gt=0)
    num_favourite_categories_per_customer: int = Field(default=3, ge=1)
    num_candidates_per_category: int = Field(default=25, ge=1)
    num_popular_candidates_per_customer: int = Field(default=25, ge=0)


class RunSettings(SettingsModel):
    mode: Literal["smoke", "full"] = "full"
    seed: int = Field(default=88, ge=0, le=2**32 - 1)
    polars_threads: int = Field(default=4, gt=0)
    smoke_customers: int = Field(default=200, gt=0)
    download_timeout_seconds: float = Field(default=30, gt=0)
    download_attempts: int = Field(default=3, gt=0)
    logging_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class FeatureSettings(SettingsModel):
    clustering_enabled: bool = False
    customer_clusters_k: int = Field(default=5, ge=2)
    product_semantic_clusters_k: int = Field(default=40, ge=2)
    minilm_cache_dir: Path | None = None


class Settings(SettingsModel):
    paths: Paths
    temporal: Temporal
    model_type: Literal["XGBoost"] = "XGBoost"
    candidates: CandidateSettings = CandidateSettings()
    run: RunSettings = RunSettings()
    features: FeatureSettings = FeatureSettings()
    xgboost: XGBoostConfig = XGBoostConfig()


def read_yaml(path: Path) -> dict[str, object]:
    try:
        values = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(values, dict) or any(not isinstance(key, str) for key in values):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return values


def load_settings(base: Path, override: Path | None = None) -> Settings:
    config = read_yaml(base)
    if override is not None:
        for section, value in read_yaml(override).items():
            previous = config.get(section)
            config[section] = previous | value if isinstance(value, dict) and isinstance(previous, dict) else value
    settings = Settings.model_validate(config)
    paths = {key: (base.parent.parent / value).resolve() for key, value in settings.paths}
    features = settings.features
    if features.minilm_cache_dir is not None:
        features = features.model_copy(
            update={"minilm_cache_dir": (base.parent.parent / features.minilm_cache_dir).resolve()}
        )
    return settings.model_copy(update={"paths": Paths.model_validate(paths), "features": features})


def configure_resources(settings: Settings) -> None:
    os.environ.setdefault("POLARS_MAX_THREADS", str(settings.run.polars_threads))
