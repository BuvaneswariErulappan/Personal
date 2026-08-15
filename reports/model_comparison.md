# SmartDelivery ETA - Model Comparison

## Objective

Predict delivery ETA in minutes using delivery distance, location, time, traffic, weather, and vehicle information.

## Evaluation Metrics

### MAE

Mean Absolute Error measures the average absolute difference between predicted and actual ETA.

Lower is better.

### RMSE

Root Mean Squared Error gives more weight to larger prediction errors.

Lower is better.

### R²

R² measures how much variation in the target is explained by the model.

Higher is better.

## Initial Model Comparison

Three models were evaluated:

1. Linear Regression
2. Random Forest
3. Gradient Boosting

## Gradient Boosting Hyperparameter Experiments

| n_estimators | learning_rate | max_depth | MAE | RMSE | R² |
|---:|---:|---:|---:|---:|---:|
| 150 | 0.05 | 4 | 2.466622 | 3.103758 | 0.961453 |
| 250 | 0.03 | 4 | 2.467322 | 3.107025 | 0.961372 |
| 100 | 0.10 | 3 | 2.473884 | 3.108984 | 0.961323 |
| 200 | 0.05 | 5 | 2.477871 | 3.113551 | 0.961210 |

## Selected Model

Gradient Boosting Regressor was selected with:

- n_estimators: 150
- learning_rate: 0.05
- max_depth: 4
- random_state: 42

## Selection Reason

The selected configuration achieved the lowest MAE and RMSE and the highest R² among the tested Gradient Boosting configurations.

The resulting MAE is approximately 2.47 minutes, meaning that the model's predictions differ from the actual ETA by approximately 2.47 minutes on average on the test dataset.

## Reproducibility

The experiment uses a fixed random seed of 42 and logs model hyperparameters and evaluation metrics using MLflow.

The complete preprocessing and model pipeline is saved as the production model artifact.