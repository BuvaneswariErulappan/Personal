from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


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


# ============================================================
# Load dataset
# ============================================================

df = pd.read_csv(DATA_FILE)

TARGET = "actual_eta_minutes"

X = df.drop(columns=[TARGET, "delivery_id"])

y = df[TARGET]


# ============================================================
# Features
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
# Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)


# ============================================================
# Experiment configurations
# ============================================================

experiments = [

    {
        "n_estimators": 100,
        "learning_rate": 0.10,
        "max_depth": 3,
    },

    {
        "n_estimators": 150,
        "learning_rate": 0.05,
        "max_depth": 4,
    },

    {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 5,
    },

    {
        "n_estimators": 250,
        "learning_rate": 0.03,
        "max_depth": 4,
    },
]


# ============================================================
# MLflow
# ============================================================

mlflow.set_experiment(
    "SmartDelivery-ETA-Tuning"
)


results = []


# ============================================================
# Run experiments
# ============================================================

for config in experiments:

    print("\n" + "=" * 60)

    print(
        "Experiment:",
        config
    )

    print("=" * 60)

    model = GradientBoostingRegressor(
        n_estimators=config["n_estimators"],
        learning_rate=config["learning_rate"],
        max_depth=config["max_depth"],
        random_state=RANDOM_STATE,
    )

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

    with mlflow.start_run():

        pipeline.fit(
            X_train,
            y_train
        )

        predictions = pipeline.predict(
            X_test
        )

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

        # Parameters
        mlflow.log_params(
            config
        )

        mlflow.log_param(
            "random_state",
            RANDOM_STATE
        )

        mlflow.log_param(
            "test_size",
            0.20
        )

        # Metrics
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

        # Model
        mlflow.sklearn.log_model(
           pipeline,
           name="model",
           skops_trusted_types=["numpy.dtype"]
        )

        results.append(
            {
                **config,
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
# Results
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "mae"
)

print("\n")
print("=" * 60)
print("HYPERPARAMETER EXPERIMENT RESULTS")
print("=" * 60)

print(
    results_df.to_string(
        index=False
    )
)