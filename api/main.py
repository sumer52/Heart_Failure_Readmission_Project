"""FastAPI endpoints for a local research-only prediction demonstration."""

from __future__ import annotations

import os
import time
from collections import deque
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PatientFeatures,
    PredictionResult,
    SinglePredictionResponse,
)
from api.services.predictor import DISCLAIMER, Predictor
from src.monitoring.metrics import AggregateMetrics

app = FastAPI(
    title="Heart Failure Readmission Research API",
    version="research-0.1.0",
    description=DISCLAIMER,
    docs_url="/docs",
    redoc_url=None,
)
_origins = [
    value.strip()
    for value in os.environ.get(
        "HF_CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
    ).split(",")
    if value.strip()
]
if "*" in _origins:
    raise RuntimeError("Wildcard CORS origins are not permitted for this API.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

metrics = AggregateMetrics()
_predictor: Predictor | None = None
_rate_lock = Lock()
_request_times: deque[float] = deque()


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor.from_environment()
    return _predictor


def reset_predictor_for_tests() -> None:
    global _predictor
    _predictor = None


@app.middleware("http")
async def bounded_requests_and_aggregate_metrics(request: Request, call_next: Any):
    started = time.perf_counter()
    route = request.url.path
    max_bytes = int(os.environ.get("HF_MAX_REQUEST_BYTES", "1048576"))
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                response = JSONResponse({"detail": "Request payload exceeds configured limit."}, status_code=413)
                metrics.record_request(route, response.status_code, (time.perf_counter() - started) * 1000)
                return response
        except ValueError:
            response = JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)
            metrics.record_request(route, response.status_code, (time.perf_counter() - started) * 1000)
            return response
    if route not in {"/health", "/metrics"}:
        limit = max(1, int(os.environ.get("HF_RATE_LIMIT_PER_MINUTE", "120")))
        now = time.monotonic()
        with _rate_lock:
            while _request_times and now - _request_times[0] >= 60:
                _request_times.popleft()
            if len(_request_times) >= limit:
                response = JSONResponse({"detail": "Research API request limit reached; retry later."}, status_code=429)
                metrics.record_request(route, response.status_code, (time.perf_counter() - started) * 1000)
                return response
            _request_times.append(now)
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        metrics.record_request(route, status, (time.perf_counter() - started) * 1000)


def _predict(records: list[dict[str, Any]], *, explain: bool) -> list[dict[str, Any]]:
    try:
        engine = get_predictor()
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Trusted model artifact is unavailable or invalid.") from exc
    try:
        predictions = engine.predict(records, explain=explain)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    for item in predictions:
        metrics.record_prediction(
            item["probability"], item["model_version"], len(item["warnings"])
        )
    return predictions


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        engine = get_predictor()
        return HealthResponse(
            status="ok", model_loaded=True, model_version=engine.model_version, disclaimer=DISCLAIMER
        )
    except Exception:
        return HealthResponse(status="degraded", model_loaded=False, model_version=None, disclaimer=DISCLAIMER)


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    try:
        engine = get_predictor()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Trusted model artifact is unavailable or invalid.") from exc
    return {
        "model_name": engine.model_name,
        "model_version": engine.model_version,
        "target": engine.metadata.get("target"),
        "approved_feature_names_in_order": engine.features,
        "threshold": engine.threshold,
        "risk_category_boundaries": {
            "lower": engine.lower_boundary,
            "upper": engine.upper_boundary,
            "status": "research quantiles; not clinical cutoffs",
        },
        "data_fingerprint": engine.metadata.get("dataset_sha256"),
        "clinical_use": "prohibited; educational/research demonstration only",
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict", response_model=SinglePredictionResponse)
def predict(request: PatientFeatures) -> SinglePredictionResponse:
    row = request.model_dump()
    item = _predict([row], explain=True)[0]
    return SinglePredictionResponse(disclaimer=DISCLAIMER, prediction=PredictionResult(**item))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    rows = [record.model_dump() for record in request.records]
    items = _predict(rows, explain=False)
    return BatchPredictionResponse(
        disclaimer=DISCLAIMER,
        predictions=[PredictionResult(**item) for item in items],
    )


@app.get("/metrics")
def aggregate_metrics() -> dict[str, Any]:
    """Aggregate process-local telemetry; contains no row-level patient data."""
    return metrics.snapshot()
