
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
# 2. LOAD TRAINED ML MODEL
# ============================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "artifacts" / "heart_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found at: {MODEL_PATH}. "
        "Run train.py first."
    )

model = joblib.load(MODEL_PATH)

print("Heart disease prediction model loaded successfully!")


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


# ============================================
# 4. HOME ROUTE
# ============================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Heart Disease Prediction API is running!",
        "status": "success"
    })


# ============================================
# 5. HEALTH CHECK ROUTE
# ============================================

@app.route("/api/health", methods=["GET"])
def health_check():

    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "message": "Prediction API is ready."
    })


# ============================================
# 6. HEART DISEASE PREDICTION ROUTE
# ============================================

@app.route("/api/predict", methods=["POST"])
def predict():

    try:

        # Read JSON request
        data = request.get_json(silent=True)

        if not isinstance(data, dict):

            return jsonify({
                "error": "Please provide valid JSON data."
            }), 400

        # Check missing features
        missing_features = [
            feature
            for feature in FEATURE_NAMES
            if feature not in data
        ]

        if missing_features:

            return jsonify({
                "error": "Missing required features.",
                "missing_features": missing_features
            }), 400

        # Convert input values to numeric
        try:

            input_values = [
                float(data[feature])
                for feature in FEATURE_NAMES
            ]

        except (ValueError, TypeError):

            return jsonify({
                "error": "All 13 feature values must be numeric."
            }), 400

        # Reject infinite and invalid values
        if not np.all(np.isfinite(input_values)):

            return jsonify({
                "error": "Feature values must be finite numbers."
            }), 400

        # Create DataFrame in the original training order
        input_df = pd.DataFrame(
            [input_values],
            columns=FEATURE_NAMES
        )

        # Predict class
        prediction = int(model.predict(input_df)[0])

        # Predict model-estimated probability
        probability = None

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            probability = float(probabilities[1])

        # Prepare response
        if prediction == 1:

            result = "Higher likelihood of heart disease"

        else:

            result = "Lower likelihood of heart disease"

        return jsonify({

            "status": "success",

            "prediction": prediction,

            "result": result,

            "estimated_probability": probability,

            "message": (
                "This is an academic machine-learning prediction, "
                "not a medical diagnosis or clinical risk assessment."
            )

        }), 200

    except Exception as error:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction could not be completed.",
            "details": str(error)
        }), 500


# ============================================
# 7. RUN FLASK SERVER
# ============================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
