"""
Step 6: FastAPI service for the Smart Inbox Triage System.

Run from the project root:
    uvicorn api.main:app --host 127.0.0.1 --port 8000

Choose the model with an environment variable (default is pytorch):
    TRIAGE_MODEL = pytorch or sklearn
Change the review threshold (default 0.60):
    CONFIDENCE_THRESHOLD = 0.60
"""

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from api.predictor import TriagePredictor
from api.schemas import (
    BatchRequest,
    BatchResponse,
    HealthResponse,
    PredictionItem,
    PredictRequest,
    PredictResponse,
)

BACKEND = os.getenv("TRIAGE_MODEL", "pytorch").strip().lower()
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The model is loaded once when the server starts, not on every request
    print(f"Loading model: {BACKEND} ...")
    app.state.predictor = TriagePredictor(BACKEND, CONFIDENCE_THRESHOLD)
    print("Model loaded. The API is ready.")
    yield


app = FastAPI(
    title="Smart Inbox Triage API",
    description=(
        "Classifies customer messages into a category and a priority. "
        "Messages with low confidence are flagged with needs_review."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    predictor = request.app.state.predictor
    return HealthResponse(
        status="ok",
        model=predictor.display_name,
        backend=predictor.backend,
        confidence_threshold=predictor.confidence_threshold,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    predictor = request.app.state.predictor

    start = time.perf_counter()
    result = predictor.predict([body.text])[0]
    latency_ms = (time.perf_counter() - start) * 1000

    return PredictResponse(
        text=body.text,
        model=predictor.display_name,
        latency_ms=round(latency_ms, 2),
        **result,
    )


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(body: BatchRequest, request: Request):
    predictor = request.app.state.predictor

    start = time.perf_counter()
    results = predictor.predict(body.texts)
    latency_ms = (time.perf_counter() - start) * 1000

    items = [
        PredictionItem(text=text, **result)
        for text, result in zip(body.texts, results)
    ]
    return BatchResponse(
        count=len(items),
        model=predictor.display_name,
        latency_ms=round(latency_ms, 2),
        results=items,
    )