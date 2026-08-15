from pathlib import Path
import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# Configuration
# ============================================================

RANDOM_STATE = 42

BEST_PARAMS = {
    "n_estimators": 150,
    "learning_rate": 0.05,
    "max_depth": 4,
}


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_dataset.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"

REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_FILE = MODEL_DIR / "best_model.pkl"

METRICS_FILE = REPORT_DIR / "best_model_metrics.json"


# ============================================================
# Load dataset
# ============================================================

print("=" * 60)
print("FINAL MODEL TRAINING")
print("=" * 60)

df = pd.read_csv(DATA_FILE)

print(f"Dataset shape: {df.shape}")


# ============================================================
# Define target
# ============================================================

TARGET = "actual_eta_minutes"

X = df.drop(
    columns=[
        TARGET,
        "delivery_id",
    ]
)

y = df[TARGET]


# ============================================================
# Define features
# ============================================================

categorical_features = [
    "traffic_level",
    "weather",
    "vehicle_type",
    "time_of_day",
]

numeric_features = [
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
    "latitude_difference",
    "longitude_difference",
]


# ============================================================
# Preprocessing
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        ),
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features,
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features,
        ),
    ]
)


# ============================================================
# Train / test split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
)


print(f"Training records: {len(X_train):,}")
print(f"Testing records : {len(X_test):,}")


# ============================================================
# Create final model
# ============================================================

model = GradientBoostingRegressor(
    n_estimators=BEST_PARAMS["n_estimators"],
    learning_rate=BEST_PARAMS["learning_rate"],
    max_depth=BEST_PARAMS["max_depth"],
    random_state=RANDOM_STATE,
)


# ============================================================
# Complete production pipeline
# ============================================================

pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "model",
            model,
        ),
    ]
)


# ============================================================
# Train
# ============================================================

print("\nTraining final model...")

pipeline.fit(
    X_train,
    y_train,
)


# ============================================================
# Evaluate
# ============================================================

predictions = pipeline.predict(
    X_test
)

mae = mean_absolute_error(
    y_test,
    predictions,
)

rmse = mean_squared_error(
    y_test,
    predictions,
) ** 0.5

r2 = r2_score(
    y_test,
    predictions,
)


# ============================================================
# Print results
# ============================================================

print("\nFINAL MODEL RESULTS")
print("-" * 40)

print(f"MAE  : {mae:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"R2   : {r2:.6f}")


# ============================================================
# Save complete pipeline
# ============================================================

joblib.dump(
    pipeline,
    MODEL_FILE,
)

print("\nModel saved to:")
print(MODEL_FILE)


# ============================================================
# Save metadata
# ============================================================

metadata = {
    "model_name": "GradientBoostingRegressor",
    "target": TARGET,
    "random_state": RANDOM_STATE,
    "test_size": 0.20,
    "hyperparameters": BEST_PARAMS,
    "metrics": {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    },
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
}


with open(
    METRICS_FILE,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        metadata,
        file,
        indent=4,
    )


print("\nMetadata saved to:")
print(METRICS_FILE)


# ============================================================
# MLflow
# ============================================================

mlflow.set_experiment(
    "SmartDelivery-ETA"
)

with mlflow.start_run(
    run_name="final_production_model"
):

    mlflow.log_params(
        BEST_PARAMS
    )

    mlflow.log_param(
        "random_state",
        RANDOM_STATE,
    )

    mlflow.log_param(
        "test_size",
        0.20,
    )

    mlflow.log_metric(
        "mae",
        mae,
    )

    mlflow.log_metric(
        "rmse",
        rmse,
    )

    mlflow.log_metric(
        "r2",
        r2,
    )

    mlflow.sklearn.log_model(
        pipeline,
        name="model",
        skops_trusted_types=["numpy.dtype"]
    )


print("\nFinal production model training completed.")