"""
Flask API that serves the trained insurance model.

  /          form to enter customer details (index.html)
  /predict   POST from the form, returns the predicted charges (result.html)
  /health    JSON: is the model loaded, which version, its test scores

The model file is baked into the Docker image at build time (model/model.pkl).
"""
import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

MODEL_PATH = os.environ.get("MODEL_PATH", "model/model.pkl")
METRICS_PATH = os.environ.get("METRICS_PATH", "model/metrics.json")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "local")   # git commit, set at build

app = Flask(__name__)
model = joblib.load(MODEL_PATH)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # One row with the same column names the model was trained on
    features = pd.DataFrame([{
        "age": float(request.form["age"]),
        "sex": request.form["sex"],
        "bmi": float(request.form["bmi"]),
        "children": int(request.form["children"]),
        "smoker": request.form["smoker"],
        "region": request.form["region"],
    }])
    charges = model.predict(features)[0]
    return render_template("result.html", prediction=f"${charges:,.2f}",
                           details=features.iloc[0].to_dict(), version=MODEL_VERSION)


@app.route("/health")
def health():
    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
    return jsonify(status="ok", model_version=MODEL_VERSION, metrics=metrics)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
