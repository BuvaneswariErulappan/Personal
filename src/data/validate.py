import json
from pathlib import Path

import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "deliveries.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

VALID_DATA_FILE = PROCESSED_DIR / "valid_deliveries.csv"

REPORT_FILE = PROCESSED_DIR / "validation_report.json"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Expected schema
# ============================================================

REQUIRED_COLUMNS = [
    "delivery_id",
    "pickup_latitude",
    "pickup_longitude",
    "dropoff_latitude",
    "dropoff_longitude",
    "delivery_timestamp",
    "hour",
    "day_of_week",
    "is_weekend",
    "distance_km",
    "traffic_level",
    "weather",
    "vehicle_type",
    "actual_eta_minutes",
]


# ============================================================
# Load data
# ============================================================

print("=" * 60)
print("DATA VALIDATION PIPELINE")
print("=" * 60)

print(f"\nReading: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

original_row_count = len(df)

print(f"Rows loaded: {original_row_count:,}")


# ============================================================
# 1. Schema validation
# ============================================================

missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]

extra_columns = [
    column
    for column in df.columns
    if column not in REQUIRED_COLUMNS
]


# ============================================================
# 2. Duplicate validation
# ============================================================

duplicate_count = df["delivery_id"].duplicated().sum()


# ============================================================
# 3. Timestamp validation
# ============================================================

parsed_timestamp = pd.to_datetime(
    df["delivery_timestamp"],
    errors="coerce"
)

invalid_timestamp_count = parsed_timestamp.isna().sum()

df["delivery_timestamp"] = parsed_timestamp


# ============================================================
# 4. GPS validation
# ============================================================

gps_columns = [
    "pickup_latitude",
    "pickup_longitude",
    "dropoff_latitude",
    "dropoff_longitude",
]

missing_gps_count = df[gps_columns].isna().any(axis=1).sum()


invalid_latitude_count = (
    (df["pickup_latitude"].notna())
    & (
        (df["pickup_latitude"] < -90)
        | (df["pickup_latitude"] > 90)
    )
).sum()

invalid_latitude_count += (
    (df["dropoff_latitude"].notna())
    & (
        (df["dropoff_latitude"] < -90)
        | (df["dropoff_latitude"] > 90)
    )
).sum()


invalid_longitude_count = (
    (df["pickup_longitude"].notna())
    & (
        (df["pickup_longitude"] < -180)
        | (df["pickup_longitude"] > 180)
    )
).sum()

invalid_longitude_count += (
    (df["dropoff_longitude"].notna())
    & (
        (df["dropoff_longitude"] < -180)
        | (df["dropoff_longitude"] > 180)
    )
).sum()


# ============================================================
# 5. Distance validation
# ============================================================

invalid_distance_count = (
    df["distance_km"] <= 0
).sum()


# ============================================================
# 6. ETA validation
# ============================================================

invalid_eta_count = (
    df["actual_eta_minutes"] <= 0
).sum()


# ============================================================
# 7. Categorical validation
# ============================================================

valid_traffic = {
    "Low",
    "Medium",
    "High",
}

valid_weather = {
    "Clear",
    "Cloudy",
    "Rainy",
}

valid_vehicle = {
    "Bike",
    "Car",
    "Van",
}


invalid_traffic_count = (
    ~df["traffic_level"].isin(valid_traffic)
).sum()

invalid_weather_count = (
    ~df["weather"].isin(valid_weather)
).sum()

invalid_vehicle_count = (
    ~df["vehicle_type"].isin(valid_vehicle)
).sum()


# ============================================================
# Build validation mask
# ============================================================

valid_mask = (
    df["delivery_id"].notna()
    & df["delivery_timestamp"].notna()
    & df[gps_columns].notna().all(axis=1)
    & (df["pickup_latitude"].between(-90, 90))
    & (df["dropoff_latitude"].between(-90, 90))
    & (df["pickup_longitude"].between(-180, 180))
    & (df["dropoff_longitude"].between(-180, 180))
    & (df["distance_km"] > 0)
    & (df["actual_eta_minutes"] > 0)
    & df["traffic_level"].isin(valid_traffic)
    & df["weather"].isin(valid_weather)
    & df["vehicle_type"].isin(valid_vehicle)
)


# ============================================================
# Remove duplicate delivery IDs
# ============================================================

df = df[valid_mask].copy()

df = df.drop_duplicates(
    subset=["delivery_id"],
    keep="first"
)


# ============================================================
# Final count
# ============================================================

valid_row_count = len(df)

invalid_row_count = original_row_count - valid_row_count


# ============================================================
# Save valid dataset
# ============================================================

df.to_csv(
    VALID_DATA_FILE,
    index=False
)


# ============================================================
# Validation report
# ============================================================

report = {
    "input_file": str(INPUT_FILE),
    "original_row_count": int(original_row_count),
    "valid_row_count": int(valid_row_count),
    "invalid_row_count": int(invalid_row_count),
    "duplicate_count": int(duplicate_count),
    "invalid_timestamp_count": int(invalid_timestamp_count),
    "missing_gps_count": int(missing_gps_count),
    "invalid_latitude_count": int(invalid_latitude_count),
    "invalid_longitude_count": int(invalid_longitude_count),
    "invalid_distance_count": int(invalid_distance_count),
    "invalid_eta_count": int(invalid_eta_count),
    "invalid_traffic_count": int(invalid_traffic_count),
    "invalid_weather_count": int(invalid_weather_count),
    "invalid_vehicle_count": int(invalid_vehicle_count),
    "missing_columns": missing_columns,
    "extra_columns": extra_columns,
}


with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


# ============================================================
# Print report
# ============================================================

print("\nDATA QUALITY REPORT")
print("-" * 40)

for key, value in report.items():

    if key not in [
        "input_file",
        "missing_columns",
        "extra_columns",
    ]:

        print(f"{key}: {value}")

print("\nValid dataset saved to:")
print(VALID_DATA_FILE)

print("\nValidation report saved to:")
print(REPORT_FILE)

print("\nValidation completed successfully.")