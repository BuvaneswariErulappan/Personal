import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

RANDOM_SEED = 42
NUMBER_OF_RECORDS = 20_000

np.random.seed(RANDOM_SEED)


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DATA_DIR / "deliveries.csv"


# ============================================================
# Generate basic delivery information
# ============================================================

delivery_ids = [
    f"D{i:06d}"
    for i in range(1, NUMBER_OF_RECORDS + 1)
]


# ============================================================
# Generate timestamps
# ============================================================

start_date = pd.Timestamp("2025-01-01")
end_date = pd.Timestamp("2025-12-31")

timestamps = pd.to_datetime(
    np.random.randint(
        start_date.value // 10**9,
        end_date.value // 10**9,
        NUMBER_OF_RECORDS
    ),
    unit="s"
)


# ============================================================
# Generate pickup coordinates
# Simulating a city around Chennai
# ============================================================

pickup_latitude = np.random.uniform(
    12.90,
    13.15,
    NUMBER_OF_RECORDS
)

pickup_longitude = np.random.uniform(
    80.10,
    80.35,
    NUMBER_OF_RECORDS
)


# ============================================================
# Generate drop-off coordinates
# ============================================================

dropoff_latitude = np.random.uniform(
    12.90,
    13.15,
    NUMBER_OF_RECORDS
)

dropoff_longitude = np.random.uniform(
    80.10,
    80.35,
    NUMBER_OF_RECORDS
)


# ============================================================
# Generate delivery distance
# ============================================================

distance_km = np.random.gamma(
    shape=2.5,
    scale=2.0,
    size=NUMBER_OF_RECORDS
)

distance_km = np.clip(
    distance_km,
    0.5,
    30
)


# ============================================================
# Extract temporal features
# ============================================================

hour = timestamps.hour

day_of_week = timestamps.dayofweek

is_weekend = (day_of_week >= 5).astype(int)


# ============================================================
# Generate traffic conditions
# ============================================================

traffic_levels = np.random.choice(
    ["Low", "Medium", "High"],
    size=NUMBER_OF_RECORDS,
    p=[0.40, 0.40, 0.20]
)


# ============================================================
# Generate weather conditions
# ============================================================

weather_conditions = np.random.choice(
    ["Clear", "Cloudy", "Rainy"],
    size=NUMBER_OF_RECORDS,
    p=[0.60, 0.25, 0.15]
)


# ============================================================
# Generate vehicle types
# ============================================================

vehicle_types = np.random.choice(
    ["Bike", "Car", "Van"],
    size=NUMBER_OF_RECORDS,
    p=[0.50, 0.35, 0.15]
)


# ============================================================
# Create traffic impact
# ============================================================

traffic_impact = np.select(
    [
        traffic_levels == "Low",
        traffic_levels == "Medium",
        traffic_levels == "High"
    ],
    [
        0,
        8,
        18
    ],
    default=0
)


# ============================================================
# Create weather impact
# ============================================================

weather_impact = np.select(
    [
        weather_conditions == "Clear",
        weather_conditions == "Cloudy",
        weather_conditions == "Rainy"
    ],
    [
        0,
        4,
        10
    ],
    default=0
)


# ============================================================
# Rush-hour impact
# ============================================================

rush_hour = (
    ((hour >= 7) & (hour <= 9))
    |
    ((hour >= 17) & (hour <= 20))
)

rush_hour_impact = rush_hour.astype(int) * 7


# ============================================================
# Vehicle impact
# ============================================================

vehicle_impact = np.select(
    [
        vehicle_types == "Bike",
        vehicle_types == "Car",
        vehicle_types == "Van"
    ],
    [
        0,
        3,
        6
    ],
    default=0
)


# ============================================================
# Generate realistic ETA
# ============================================================

base_time = 8

distance_time = distance_km * 4

random_delay = np.random.normal(
    loc=0,
    scale=3,
    size=NUMBER_OF_RECORDS
)

actual_eta_minutes = (
    base_time
    + distance_time
    + traffic_impact
    + weather_impact
    + rush_hour_impact
    + vehicle_impact
    + random_delay
)


# ETA cannot be less than 5 minutes

actual_eta_minutes = np.maximum(
    actual_eta_minutes,
    5
)

actual_eta_minutes = np.round(
    actual_eta_minutes,
    2
)


# ============================================================
# Create DataFrame
# ============================================================

df = pd.DataFrame({
    "delivery_id": delivery_ids,
    "pickup_latitude": pickup_latitude,
    "pickup_longitude": pickup_longitude,
    "dropoff_latitude": dropoff_latitude,
    "dropoff_longitude": dropoff_longitude,
    "delivery_timestamp": timestamps,
    "hour": hour,
    "day_of_week": day_of_week,
    "is_weekend": is_weekend,
    "distance_km": distance_km,
    "traffic_level": traffic_levels,
    "weather": weather_conditions,
    "vehicle_type": vehicle_types,
    "actual_eta_minutes": actual_eta_minutes
})


# ============================================================
# Introduce realistic data-quality problems
# ============================================================

# 1. Missing GPS values
missing_gps_indices = np.random.choice(
    df.index,
    size=200,
    replace=False
)

df.loc[
    missing_gps_indices,
    "pickup_latitude"
] = np.nan


# 2. Invalid timestamps
invalid_timestamp_indices = np.random.choice(
    df.index,
    size=50,
    replace=False
)

df.loc[
    invalid_timestamp_indices,
    "delivery_timestamp"
] = "INVALID_TIMESTAMP"


# 3. Invalid distances
invalid_distance_indices = np.random.choice(
    df.index,
    size=50,
    replace=False
)

df.loc[
    invalid_distance_indices,
    "distance_km"
] = -5


# 4. Duplicate records

duplicate_rows = df.sample(
    n=100,
    random_state=RANDOM_SEED
)

df = pd.concat(
    [df, duplicate_rows],
    ignore_index=True
)


# ============================================================
# Save dataset
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# Print summary
# ============================================================

print("=" * 60)
print("Synthetic Delivery Dataset Generated")
print("=" * 60)

print(f"Output file : {OUTPUT_FILE}")
print(f"Rows        : {len(df):,}")
print(f"Columns     : {len(df.columns)}")

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset saved successfully!")