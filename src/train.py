"""
STAGE 2 - Model Training & Testing

Trains a Linear Regression model that predicts yearly insurance charges.

  inputs  (features) : age, sex, bmi, children, smoker, region
  output  (target)   : charges

The data is split 80% train / 20% test. The model is scored on the test set
and the run is logged to MLflow (hyperparameters + metrics).
Guard : If the R2 score is below MIN_R2 the script will fail, and this stops the pipeline,
so a poor model is never built into an image or deployed.

input : data/processed/insurance_clean.csv
output: model/model.pkl, model/metrics.json

Run:  python src/train.py
"""
import json
import os
import sys

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = "data/processed/insurance_clean.csv"
MODEL_DIR = "model"

# Hyperparameters / settings (logged to MLflow)
TEST_SIZE = 0.2
RANDOM_STATE = 42
MIN_R2 = float(os.environ.get("MIN_R2", "0.70"))   # quality gate

NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]


def build_model():
    """Encoding + regression in one sklearn Pipeline, so the Flask app can
    pass raw form values (e.g. 'male', 'yes') straight to the model."""
    encode = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numbers", "passthrough", NUMERIC),
    ])
    return Pipeline([("encode", encode), ("regression", LinearRegression())])


def main():
    df = pd.read_csv(DATA_PATH)
    X, y = df[NUMERIC + CATEGORICAL], df["charges"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    mlflow.set_experiment("insurance-charges")
    with mlflow.start_run():
        model = build_model()
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)

        mlflow.log_param("model_type", "LinearRegression")
        mlflow.log_param("test_size", TEST_SIZE)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("min_r2_gate", MIN_R2)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("mae", mae)
        mlflow.sklearn.log_model(model, name="model")

    print(f"Test R2: {r2:.3f} | Test MAE: ${mae:,.0f} | train rows: {len(X_train)}")

    # Quality gate: fail the pipeline if the model is not good enough
    if r2 < MIN_R2:
        sys.exit(f"FAILED quality gate: R2 {r2:.3f} is below {MIN_R2}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, f"{MODEL_DIR}/model.pkl")
    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump({"r2": round(r2, 4), "mae": round(mae, 2),
                   "train_rows": len(X_train), "test_rows": len(X_test)}, f, indent=2)
    print(f"Passed quality gate (R2 >= {MIN_R2}). Saved {MODEL_DIR}/model.pkl")


if __name__ == "__main__":
    main()
