from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


# ============================================================
# Application
# ============================================================

app = FastAPI(
    title="SmartDelivery ETA API",
    description="Predict delivery ETA using a trained ML model.",
    version="1.0.0",
)


# ============================================================
# Model path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "best_model.pkl"
)


# ============================================================
# Load model
# ============================================================

model = joblib.load(
    MODEL_FILE
)


# ============================================================
# Request schema
# ============================================================

class DeliveryRequest(BaseModel):

    pickup_latitude: float = Field(
        ...,
        ge=-90,
        le=90,
    )

    pickup_longitude: float = Field(
        ...,
        ge=-180,
        le=180,
    )

    dropoff_latitude: float = Field(
        ...,
        ge=-90,
        le=90,
    )

    dropoff_longitude: float = Field(
        ...,
        ge=-180,
        le=180,
    )

    distance_km: float = Field(
        ...,
        gt=0,
        le=100,
    )

    hour: int = Field(
        ...,
        ge=0,
        le=23,
    )

    day_of_week: int = Field(
        ...,
        ge=0,
        le=6,
    )

    is_weekend: int = Field(
        ...,
        ge=0,
        le=1,
    )

    is_rush_hour: int = Field(
        ...,
        ge=0,
        le=1,
    )

    time_of_day: str

    latitude_difference: float = Field(
        ...,
        ge=0,
    )

    longitude_difference: float = Field(
        ...,
        ge=0,
    )

    traffic_level: str

    weather: str

    vehicle_type: str


# ============================================================
# Root endpoint
# ============================================================

@app.get("/")
def root():

    return {
        "service": "SmartDelivery ETA API",
        "status": "running",
        "version": "1.0.0",
    }


# ============================================================
# Health endpoint
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "loaded",
    }


# ============================================================
# Prediction endpoint
# ============================================================

@app.post("/predict")
def predict(request: DeliveryRequest):

    input_data = pd.DataFrame(
        [
            request.model_dump()
        ]
    )

    prediction = model.predict(
        input_data
    )

    predicted_eta = float(
        prediction[0]
    )

    return {
        "predicted_eta_minutes": round(
            predicted_eta,
            2,
        )
    }