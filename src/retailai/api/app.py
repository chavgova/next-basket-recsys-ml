import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import cast

import polars as pl
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.base import RequestResponseEndpoint
from xgboost.core import XGBoostError

from retailai.config import Settings, configure_resources, load_settings
from retailai.data.pipeline import resolve_run
from retailai.features.history import EventIndex
from retailai.serving.model import load_model_predictor
from retailai.serving.predictor import BasketClassifier, Predictor

LOGGER = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    customer_id: str = Field(min_length=1)
    anchor_timestamp: datetime | None = None
    model_config = ConfigDict(extra="forbid")


class PredictionResponse(BaseModel):
    dataset_run_id: str
    customer_id: str
    prediction_timestamp: datetime
    product_ids: list[str]


def create_app(settings: Settings | None = None, *, classify: BasketClassifier | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.predictor = None
        try:
            override = os.environ.get("RETAILAI_OVERRIDE")
            active = settings or load_settings(
                Path(os.environ.get("RETAILAI_CONFIG", "configs/base.yaml")), Path(override) if override else None
            )
            configure_resources(active)
            expected_run_id = os.environ.get("RETAILAI_RUN_ID")
            model_dir = os.environ.get("RETAILAI_MODEL_DIR")
            bundle = Path(model_dir) if model_dir else active.paths.model_dir
            predictor = None

            if classify is not None:
                run_path = resolve_run(active, expected_run_id)
                index = EventIndex(
                    pl.read_parquet(run_path / "events.parquet"),
                    window_days=active.candidates.popularity_window_days,
                )
                predictor = Predictor(index, classify)
                run_id = run_path.name
            elif bundle is not None:
                run_id, predictor = load_model_predictor(active, bundle, expected_run_id=expected_run_id)

            if predictor is not None:
                if predictor.index.latest_timestamp is None:
                    raise ValueError("Dataset version contains no shopping events")
                application.state.predictor = predictor
                application.state.dataset_run_id = run_id

        except (OSError, ValueError, pl.exceptions.PolarsError, XGBoostError):
            LOGGER.exception("RetailAI artifacts could not be loaded")
        yield

    application = FastAPI(title="RetailAI", version="0.1.0", lifespan=lifespan)
    registry = CollectorRegistry()
    requests = Counter(
        "retailai_prediction_requests_total", "Prediction requests by HTTP status", ["status"], registry=registry
    )
    latency = Histogram("retailai_prediction_duration_seconds", "Prediction request latency", registry=registry)
    model_ready = Gauge("retailai_model_ready", "Whether a model is available for prediction", registry=registry)
    model_ready.set_function(lambda: float(getattr(application.state, "predictor", None) is not None))

    @application.middleware("http")
    async def record_prediction(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path != "/predict" or request.method != "POST":
            return await call_next(request)
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            requests.labels(status=str(status)).inc()
            latency.observe(perf_counter() - started)

    @application.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready")
    def readiness() -> dict[str, str]:
        if application.state.predictor is None:
            raise HTTPException(status_code=503, detail="Classifier or prediction data is unavailable")
        return {"status": "ready", "dataset_run_id": application.state.dataset_run_id}

    @application.post("/predict")
    def predict(request: PredictionRequest) -> PredictionResponse:
        predictor = cast(Predictor | None, application.state.predictor)

        if predictor is None:
            raise HTTPException(status_code=503, detail="Classifier or prediction data is unavailable")
        try:
            prediction = predictor.predict(request.customer_id, anchor=request.anchor_timestamp)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        return PredictionResponse.model_validate(
            {"dataset_run_id": application.state.dataset_run_id, **asdict(prediction)}
        )

    return application


app = create_app()
