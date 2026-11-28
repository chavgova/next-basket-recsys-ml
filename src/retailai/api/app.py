import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import cast

import polars as pl
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retailai.config import Settings, configure_resources, load_settings
from retailai.data.pipeline import resolve_run
from retailai.models.baselines import Baseline
from retailai.serving.predictor import Predictor

LOGGER = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    customer_id: str = Field(min_length=1)
    anchor_timestamp: datetime | None = None
    top_k: int | None = Field(default=None, ge=1)
    baseline: Baseline = Baseline.PERSONAL_RECENT


class RecommendationResponse(BaseModel):
    product_id: str
    rank: int
    previously_purchased: bool


class PredictionResponse(BaseModel):
    dataset_run_id: str
    customer_id: str
    prediction_timestamp: datetime
    baseline: Baseline
    has_personal_history: bool
    recommendations: list[RecommendationResponse]


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.predictor = None
        try:
            override = os.environ.get("RETAILAI_OVERRIDE")
            active = settings or load_settings(
                Path(os.environ.get("RETAILAI_CONFIG", "configs/base.yaml")), Path(override) if override else None
            )
            configure_resources(active)
            run_path = resolve_run(active, os.environ.get("RETAILAI_RUN_ID"))
            predictor = Predictor.from_events(pl.read_parquet(run_path / "events.parquet"), active.candidates)

            if predictor.index.latest_timestamp is None:
                raise ValueError("Dataset version contains no shopping events")

            application.state.predictor = predictor
            application.state.dataset_run_id = run_path.name

        except (OSError, ValueError, pl.exceptions.PolarsError):
            LOGGER.exception("RetailAI artifacts could not be loaded")
        yield

    application = FastAPI(title="RetailAI", version="0.1.0", lifespan=lifespan)

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready")
    def readiness() -> dict[str, str]:
        if application.state.predictor is None:
            raise HTTPException(status_code=503, detail="Prediction artifacts are unavailable")
        return {"status": "ready", "dataset_run_id": application.state.dataset_run_id}

    @application.post("/predict")
    def predict(request: PredictionRequest) -> PredictionResponse:
        predictor = cast(Predictor | None, application.state.predictor)

        if predictor is None:
            raise HTTPException(status_code=503, detail="Prediction artifacts are unavailable")
        try:
            prediction = predictor.predict(
                request.customer_id,
                anchor=request.anchor_timestamp,
                top_k=request.top_k,
                rule=request.baseline,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        return PredictionResponse.model_validate(
            {"dataset_run_id": application.state.dataset_run_id, **asdict(prediction)}
        )

    return application


app = create_app()
