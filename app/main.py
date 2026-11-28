"""
FastAPI Prediction Service for Indore Fisherfolk Cooperative (MP056)

Endpoints:
- GET  /health   -> {"status": "ok"}
- POST /predict  -> returns catch_kg prediction using champion model

Client Rules (PROBLEM.md Section 5):
1. net_length_m <= 2500 (reject above 2500 with 422)
2. trip_hours >= 1.5   (reject below 1.5 with 422)
"""
import time
from pathlib import Path
from typing import Dict, Any
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from app.logging_conf import setup_logger

logger = setup_logger("mp056-api")

# Global reference for champion model
model = None


def load_model():
    """Loads the champion model from disk if not already loaded."""
    global model
    if model is None:
        base_dir = Path(__file__).resolve().parent.parent
        model_path = base_dir / "models" / "model.joblib"

        if not model_path.exists():
            logger.error(f"Model file not found at {model_path}")
            raise RuntimeError(f"Champion model not found at {model_path}")

        model = joblib.load(model_path)
        logger.info("Champion model loaded successfully from models/model.joblib")
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads the registered champion model on startup."""
    load_model()
    yield


# Eagerly load model on import so it's always ready for TestClient and API calls
try:
    load_model()
except Exception as exc:
    logger.warning(f"Initial model loading deferred: {exc}")


app = FastAPI(
    title="MP056 - Fishing Boat Catch Prediction API",
    version="1.0",
    lifespan=lifespan
)


class CatchPredictionRequest(BaseModel):
    """
    Schema with exactly the 8 fields from PROBLEM.md Section 5.
    Validation rules are enforced using pydantic Field constraints (HTTP 422).
    """
    trip_hours: float = Field(
        ...,
        ge=1.5,
        description="Trip length in hours (minimum 1.5, lower rejected as typing error)"
    )
    distance_from_shore_km: float = Field(
        ...,
        ge=0.0,
        description="Furthest distance out from shore in km"
    )
    crew: float = Field(
        ...,
        description="Number of crew on board"
    )
    wave_height_m: float = Field(
        ...,
        description="Average wave height in metres"
    )
    water_temp_c: float = Field(
        ...,
        description="Sea surface temperature in Celsius"
    )
    net_length_m: float = Field(
        ...,
        le=2500.0,
        description="Net length in metres (maximum 2500, higher rejected as impossible)"
    )
    boat: str = Field(
        ...,
        description="Boat type (e.g., country_boat, motorised, trawler)"
    )
    harbour: str = Field(
        ...,
        description="Home harbour (e.g., North Jetty, South Jetty, Lagoon)"
    )


class CatchPredictionResponse(BaseModel):
    prediction: float


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check() -> Dict[str, str]:
    """Health check endpoint required for Kubernetes probes."""
    return {"status": "ok"}


@app.post("/predict", response_model=CatchPredictionResponse)
def predict_catch(request: CatchPredictionRequest) -> CatchPredictionResponse:
    """Predicts catch_kg based on fishing trip parameters."""
    global model
    if model is None:
        model = load_model()
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded."
        )

    start_time = time.perf_counter()

    # Create input DataFrame with exact columns expected by the trained pipeline
    input_df = pd.DataFrame([{
        "trip_hours": request.trip_hours,
        "distance_from_shore_km": request.distance_from_shore_km,
        "crew": request.crew,
        "wave_height_m": request.wave_height_m,
        "water_temp_c": request.water_temp_c,
        "net_length_m": request.net_length_m,
        "boat": request.boat,
        "harbour": request.harbour
    }])

    # Run inference through champion pipeline
    predicted_val = float(model.predict(input_df)[0])
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # JSON structured logging to stdout (no personal data)
    logger.info(
        "prediction_completed",
        extra={
            "extra_data": {
                "event": "prediction",
                "predicted_catch_kg": round(predicted_val, 2),
                "boat": request.boat,
                "harbour": request.harbour,
                "latency_ms": latency_ms
            }
        }
    )

    return CatchPredictionResponse(prediction=predicted_val)