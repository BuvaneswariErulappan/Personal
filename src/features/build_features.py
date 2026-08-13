from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "valid_deliveries.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_dataset.csv"
)


# ============================================================
# Load validated data
# ============================================================

print("=" * 60)
print("FEATURE ENGINEERING PIPELINE")
print("=" * 60)

df = pd.read_csv(INPUT_FILE)

df["delivery_timestamp"] = pd.to_datetime(
    df["delivery_timestamp"]
)


# ============================================================
# Time-based features
# ============================================================

df["hour"] = df["delivery_timestamp"].dt.hour

df["day_of_week"] = (
    df["delivery_timestamp"].dt.dayofweek
)

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)


# ============================================================
# Rush-hour feature
# ============================================================

df["is_rush_hour"] = (
    (
        (df["hour"] >= 7)
        & (df["hour"] <= 9)
    )
    |
    (
        (df["hour"] >= 17)
        & (df["hour"] <= 20)
    )
).astype(int)


# ============================================================
# Time-of-day category
# ============================================================

def get_time_of_day(hour):

    if 5 <= hour < 12:
        return "Morning"

    if 12 <= hour < 17:
        return "Afternoon"

    if 17 <= hour < 21:
        return "Evening"

    return "Night"


df["time_of_day"] = df["hour"].apply(
    get_time_of_day
)


# ============================================================
# Location-based features
# ============================================================

# Approximate latitude difference

df["latitude_difference"] = (
    df["dropoff_latitude"]
    - df["pickup_latitude"]
).abs()


# Approximate longitude difference

df["longitude_difference"] = (
    df["dropoff_longitude"]
    - df["pickup_longitude"]
).abs()


# ============================================================
# Distance sanity feature
# ============================================================

df["distance_log"] = np.log1p(
    df["distance_km"]
)


# ============================================================
# Select model-ready columns
# ============================================================

model_columns = [
    "delivery_id",

    "pickup_latitude",
    "pickup_longitude",

    "dropoff_latitude",
    "dropoff_longitude",

    "distance_km",
    "distance_log",

    "hour",
    "day_of_week",
    "is_weekend",
    "is_rush_hour",

    "time_of_day",

    "latitude_difference",
    "longitude_difference",

    "traffic_level",
    "weather",
    "vehicle_type",

    "actual_eta_minutes",
]


model_df = df[model_columns].copy()


# ============================================================
# Save processed dataset
# ============================================================

model_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# Summary
# ============================================================

print(f"\nInput records : {len(df):,}")
print(f"Output records: {len(model_df):,}")

print("\nEngineered columns:")

for column in model_df.columns:
    print(f" - {column}")

print("\nProcessed dataset saved to:")
print(OUTPUT_FILE)

print("\nFeature engineering completed successfully.")