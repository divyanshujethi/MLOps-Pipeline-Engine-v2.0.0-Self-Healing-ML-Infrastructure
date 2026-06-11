import logging
import time
import os
from typing import Dict, Optional, List, Any
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel, Field

from model_registry.model_registry_client import ModelRegistry
from monitoring.logging.prediction_logger import PredictionLogger, PredictionLogEntry

logger = logging.getLogger(__name__)


class PredictRequest(BaseModel):
    features: Dict[str, Any]
    request_id: Optional[str] = None
    model_version: Optional[str] = None


class PredictResponse(BaseModel):
    prediction: int
    probability: float
    model_name: str
    model_version: str
    threshold: float = 0.5
    inference_time_ms: float
    request_id: Optional[str] = None


class BatchPredictRequest(BaseModel):
    instances: List[Dict[str, Any]]
    model_version: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    uptime_seconds: float
    total_predictions: int
    active_model_stage: Optional[str] = None


class ServingState:
    def __init__(self, config: dict):
        self.config = config
        self.registry = ModelRegistry(config)
        self.prediction_logger = PredictionLogger(config)
        self.current_model = None
        self.current_model_name: Optional[str] = None
        self.current_model_version: Optional[str] = None
        self.current_model_stage: Optional[str] = None
        self.threshold: float = 0.5
        self.total_predictions = 0
        self.start_time = time.time()
        self._load_production_model()

    def _load_production_model(self):
        try:
            prod = self.registry.get_production_model("ctr_xgboost")
            if prod:
                self.current_model = self.registry.download_model(
                    prod["name"], prod["version"]
                )
                self.current_model_name = prod["name"]
                self.current_model_version = prod["version"]
                self.current_model_stage = prod["stage"]
                logger.info(
                    f"Loaded production model: {prod['name']} v{prod['version']}"
                )
        except Exception as e:
            logger.error(f"Failed to load production model: {e}")

    def load_model_version(self, model_name: str, version: str):
        self.current_model = self.registry.download_model(model_name, version)
        self.current_model_name = model_name
        self.current_model_version = version
        self.current_model_stage = None
        logger.info(f"Loaded {model_name} v{version}")

    def predict(self, features: Dict[str, Any]) -> tuple:
        self.total_predictions += 1
        if self.current_model is None:
            raise RuntimeError("No model loaded")

        inference_start = time.time()
        X = self._features_to_array(features)
        proba = self.current_model.predict_proba(X.reshape(1, -1))[0, 1]
        inference_time = (time.time() - inference_start) * 1000

        return proba, inference_time

    def _features_to_array(self, features: Dict) -> np.ndarray:
        default_features = [
            "user_age", "session_duration_sec", "pages_viewed",
            "ad_bid_price", "hour_of_day",
        ]
        array = []
        for f in default_features:
            array.append(float(features.get(f, 0)))
        return np.array(array, dtype=np.float32)


state: Optional[ServingState] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global state
    state = ServingState({})
    yield


app = FastAPI(
    title="MLOps Model Serving API",
    description="Production model serving with canary, shadow, and rollback support",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health():
    global state
    return HealthResponse(
        status="healthy" if state and state.current_model else "degraded",
        model_loaded=state.current_model is not None if state else False,
        model_name=state.current_model_name if state else None,
        model_version=state.current_model_version if state else None,
        uptime_seconds=time.time() - state.start_time if state else 0,
        total_predictions=state.total_predictions if state else 0,
        active_model_stage=state.current_model_stage if state else None,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    global state
    if state is None or state.current_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        probability, inference_time = state.predict(request.features)
        prediction = int(probability >= state.threshold)

        entry = PredictionLogEntry(
            features=request.features,
            prediction=prediction,
            probability=probability,
            model_name=state.current_model_name or "unknown",
            model_version=state.current_model_version or "unknown",
            request_id=request.request_id or f"req_{int(time.time()*1000)}",
            latency_ms=inference_time,
        )
        state.prediction_logger.log(entry)

        return PredictResponse(
            prediction=prediction,
            probability=round(float(probability), 6),
            model_name=state.current_model_name or "unknown",
            model_version=state.current_model_version or "unknown",
            inference_time_ms=round(inference_time, 2),
            request_id=request.request_id,
        )

    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch_predict")
async def batch_predict(request: BatchPredictRequest):
    global state
    if state is None or state.current_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(request.instances) > 1000:
        raise HTTPException(status_code=400, detail="Max 1000 instances per batch")

    results = []
    for instance in request.instances:
        try:
            probability, inference_time = state.predict(instance)
            results.append({
                "prediction": int(probability >= state.threshold),
                "probability": round(float(probability), 6),
                "inference_time_ms": round(inference_time, 2),
            })
        except Exception as e:
            results.append({"error": str(e)})

    return {
        "predictions": results,
        "model_name": state.current_model_name,
        "model_version": state.current_model_version,
        "total_time_ms": round(sum(r.get("inference_time_ms", 0) for r in results if "inference_time_ms" in r), 2),
    }


@app.post("/deploy/canary")
async def deploy_canary(model_name: str, version: str, traffic_percent: float = 5):
    global state
    logger.info(f"Canary deploy: {model_name} v{version} at {traffic_percent}%")
    state.load_model_version(model_name, version)
    return {"status": "canary_deployed", "model": f"{model_name}:{version}", "traffic": traffic_percent}


@app.post("/deploy/rollback")
async def rollback():
    global state
    if state is None:
        raise HTTPException(status_code=503)
    target = state.registry.rollback("ctr_xgboost")
    if target:
        state.load_model_version("ctr_xgboost", target)
        return {"status": "rolled_back", "version": target}
    raise HTTPException(status_code=500, detail="Rollback failed")


@app.post("/deploy/promote")
async def promote(model_name: str, version: str):
    global state
    registry = ModelRegistry({})
    success = registry.promote_to_production(model_name, version)
    if success:
        state.load_model_version(model_name, version)
        return {"status": "promoted", "model": f"{model_name}:{version}"}
    raise HTTPException(status_code=400, detail="Promotion failed")


@app.get("/models")
async def list_models():
    global state
    registry = ModelRegistry({})
    return {"models": registry.get_model_versions("ctr_xgboost")}


@app.get("/metrics", response_class=HTMLResponse)
async def prometheus_metrics():
    global state
    metrics = []
    if state:
        metrics.append(f'# HELP mlops_total_predictions Total predictions served')
        metrics.append(f'# TYPE mlops_total_predictions counter')
        metrics.append(f'mlops_total_predictions {state.total_predictions}')
        metrics.append(f'# HELP mlops_model_uptime_seconds Model uptime')
        metrics.append(f'# TYPE mlops_model_uptime_seconds gauge')
        metrics.append(f'mlops_model_uptime_seconds {time.time() - state.start_time}')
        metrics.append(f'# HELP mlops_model_info Model metadata')
        metrics.append(f'# TYPE mlops_model_info gauge')
        metrics.append(f'mlops_model_info{{model_name="{state.current_model_name or ""}",version="{state.current_model_version or ""}",stage="{state.current_model_stage or ""}"}} 1')
    return HTMLResponse(content="\n".join(metrics), media_type="text/plain")


@app.middleware("http")
async def add_headers(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    response.headers["X-MLOps-Version"] = "2.0.0"
    response.headers["X-Process-Time-Ms"] = str(round((time.time() - start) * 1000, 2))
    return response
