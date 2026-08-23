from pathlib import Path

import joblib
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "best_model.pkl"
)


# ============================================================
# Load model
# ============================================================

print("Loading production model...")

model = joblib.load(MODEL_FILE)

print("Model loaded successfully.")


# ============================================================
# New delivery
# ============================================================

new_delivery = pd.DataFrame(
    [
        {
            "pickup_latitude": 13.0500,
            "pickup_longitude": 80.2200,

            "dropoff_latitude": 13.0800,
            "dropoff_longitude": 80.2700,

            "distance_km": 8.5,
            "distance_log": 2.2513,

            "hour": 18,
            "day_of_week": 4,
            "is_weekend": 0,
            "is_rush_hour": 1,

            "time_of_day": "Evening",

            "latitude_difference": 0.0300,
            "longitude_difference": 0.0500,

            "traffic_level": "High",
            "weather": "Rainy",
            "vehicle_type": "Bike",
        }
    ]
)


# ============================================================
# Prediction
# ============================================================

prediction = model.predict(
    new_delivery
)


predicted_eta = float(
    prediction[0]
)


# ============================================================
# Result
# ============================================================

print("\nPrediction")
print("-" * 40)

print(
    f"Predicted ETA: {predicted_eta:.2f} minutes"
)