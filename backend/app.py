import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from flask import Flask, request, jsonify
from flask_cors import CORS


# ============================================
# 1. INITIALIZE FLASK APPLICATION
# ============================================

app = Flask(__name__)

CORS(app)


# ============================================
# 2. LOAD TRAINED ML MODELS
# ============================================

BASE_DIR = Path(__file__).resolve().parent

ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_CONFIG = {
    "logistic": {
        "name": "Logistic Regression",
        "path": ARTIFACT_DIR / "logistic_model.joblib",
    },
    "random_forest": {
        "name": "Random Forest",
        "path": ARTIFACT_DIR / "random_forest_model.joblib",
    },
    "hybrid": {
        "name": "Hybrid MI + RFE + Ensemble",
        "path": ARTIFACT_DIR / "heart_model.joblib",
    },
}

METRICS_PATH = ARTIFACT_DIR / "metrics.json"

MODELS = {}

for model_key, model_info in MODEL_CONFIG.items():
    model_path = model_info["path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {model_path}. "
            "Run train.py first."
        )

    MODELS[model_key] = joblib.load(model_path)
    print(f"Loaded model: {model_info['name']}")

print("Heart disease prediction models loaded successfully!")


# ============================================
# 3. DEFINE INPUT FEATURES
# ============================================

FEATURE_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]

MODEL_ALIASES = {
    "logistic_regression": "logistic",
    "logisticregression": "logistic",
    "randomforest": "random_forest",
    "random forest": "random_forest",
    "ensemble": "hybrid",
}

DISCLAIMER = (
    "This is an academic machine-learning prediction, "
    "not a medical diagnosis or clinical risk assessment."
)


def _prepare_input(data):
    if not isinstance(data, dict):
        return None, (
            jsonify({"error": "Please provide valid JSON data."}),
            400,
        )

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in data
    ]

    if missing_features:
        return None, (
            jsonify({
                "error": "Missing required features.",
                "missing_features": missing_features,
            }),
            400,
        )

    try:
        input_values = [
            float(data[feature])
            for feature in FEATURE_NAMES
        ]
    except (ValueError, TypeError):
        return None, (
            jsonify({"error": "All 13 feature values must be numeric."}),
            400,
        )

    if not np.all(np.isfinite(input_values)):
        return None, (
            jsonify({"error": "Feature values must be finite numbers."}),
            400,
        )

    input_df = pd.DataFrame(
        [input_values],
        columns=FEATURE_NAMES,
    )

    return input_df, None


def _build_prediction(input_df, model_key):
    model = MODELS[model_key]

    prediction = int(model.predict(input_df)[0])

    probability = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        probability = float(probabilities[1])

    if prediction == 1:
        result = "Higher likelihood of heart disease"
    else:
        result = "Lower likelihood of heart disease"

    return {
        "model": model_key,
        "model_name": MODEL_CONFIG[model_key]["name"],
        "prediction": prediction,
        "result": result,
        "estimated_probability": probability,
    }


# ============================================
# 4. HOME ROUTE
# ============================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Heart Disease Prediction API is running!",
        "status": "success",
        "endpoints": [
            "/api/health",
            "/api/metrics",
            "/api/predict",
            "/api/predict-all",
        ],
    })


# ============================================
# 5. HEALTH CHECK ROUTE
# ============================================

@app.route("/api/health", methods=["GET"])
def health_check():

    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "models_loaded": list(MODEL_CONFIG.keys()),
        "message": "Prediction API is ready.",
    })


# ============================================
# 6. METRICS ROUTE
# ============================================

@app.route("/api/metrics", methods=["GET"])
def get_metrics():

    if not METRICS_PATH.exists():
        return jsonify({
            "error": "Evaluation metrics not found. Run train.py first."
        }), 404

    import json

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    return jsonify(metrics), 200


# ============================================
# 7. SINGLE-MODEL PREDICTION ROUTE
# ============================================

@app.route("/api/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json(silent=True)

        input_df, error = _prepare_input(data)

        if error:
            return error

        requested_model = data.get("model", "hybrid") or "hybrid"
        model_key = str(requested_model).strip().lower()
        model_key = MODEL_ALIASES.get(model_key, model_key)

        if model_key not in MODEL_CONFIG:
            return jsonify({
                "error": f"Unknown model '{requested_model}'.",
                "available_models": list(MODEL_CONFIG.keys()),
            }), 400

        payload = _build_prediction(input_df, model_key)
        payload.update({
            "status": "success",
            "message": DISCLAIMER,
        })

        return jsonify(payload), 200

    except Exception as error:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "Prediction could not be completed.",
            "details": str(error),
        }), 500


# ============================================
# 8. ALL-MODELS PREDICTION ROUTE
# ============================================

@app.route("/api/predict-all", methods=["POST"])
def predict_all():

    try:
        data = request.get_json(silent=True)

        input_df, error = _prepare_input(data)

        if error:
            return error

        results = {
            model_key: _build_prediction(input_df, model_key)
            for model_key in MODEL_CONFIG
        }

        return jsonify({
            "status": "success",
            "default_model": "hybrid",
            "results": results,
            "message": DISCLAIMER,
        }), 200

    except Exception as error:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "Prediction could not be completed.",
            "details": str(error),
        }), 500


# ============================================
# 9. RUN FLASK SERVER
# ============================================

if __name__ == "__main__":

    app.run(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    )
