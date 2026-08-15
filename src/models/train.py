from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)

# ============================================================
# Configuration
# ============================================================

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_dataset.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Load data
# ============================================================

print("=" * 60)
print("MODEL TRAINING")
print("=" * 60)

df = pd.read_csv(DATA_FILE)

print(f"Dataset shape: {df.shape}")


# ============================================================
# Remove identifier
# ============================================================

df = df.drop(
    columns=["delivery_id"]
)


# ============================================================
# Define target
# ============================================================

TARGET = "actual_eta_minutes"

X = df.drop(
    columns=[TARGET]
)

y = df[TARGET]


# ============================================================
# Define feature groups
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
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        ),
    ]
)


# ============================================================
# Train/test split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)


print(f"Training records: {len(X_train):,}")
print(f"Testing records : {len(X_test):,}")


# ============================================================
# MLflow
# ============================================================

mlflow.set_experiment(
    "SmartDelivery-ETA"
)


# ============================================================
# Model definitions
# ============================================================

models = {

    "linear_regression": LinearRegression(),

    "random_forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    "gradient_boosting": GradientBoostingRegressor(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=4,
    random_state=RANDOM_STATE
),
}


# ============================================================
# Train models
# ============================================================

results = []


for model_name, model in models.items():

    print("\n" + "=" * 60)

    print(
        f"Training model: {model_name}"
    )

    print("=" * 60)

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                model
            ),
        ]
    )

    with mlflow.start_run(
        run_name=model_name
    ):

        # Train
        pipeline.fit(
            X_train,
            y_train
        )

        # Predict
        predictions = pipeline.predict(
            X_test
        )

        # Metrics
        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = mean_squared_error(
            y_test,
            predictions
        ) ** 0.5

        r2 = r2_score(
            y_test,
            predictions
        )

        # Log parameters
        mlflow.log_param(
            "model",
            model_name
        )

        mlflow.log_param(
            "random_state",
            RANDOM_STATE
        )

        mlflow.log_param(
            "test_size",
            0.20
        )

        # Log metrics
        mlflow.log_metric(
            "mae",
            mae
        )

        mlflow.log_metric(
            "rmse",
            rmse
        )

        mlflow.log_metric(
            "r2",
            r2
        )

        # Log model
        mlflow.sklearn.log_model(
          pipeline,
          name="model",
        skops_trusted_types=["numpy.dtype"]
        )

        # Store results
        results.append(
            {
                "model": model_name,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
            }
        )

        print(
            f"MAE  : {mae:.4f}"
        )

        print(
            f"RMSE : {rmse:.4f}"
        )

        print(
            f"R2   : {r2:.4f}"
        )


# ============================================================
# Compare models
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    results_df.sort_values(
        "mae"
    )
)


# ============================================================
# Select best model
# ============================================================

best_model_name = (
    results_df
    .sort_values("mae")
    .iloc[0]["model"]
)

print(
    f"\nBest model based on MAE: "
    f"{best_model_name}"
)