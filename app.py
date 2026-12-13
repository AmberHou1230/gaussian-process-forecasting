"""Serve the locally trained model using the same month encoding as training."""
import joblib
from flask import Flask, jsonify, request

from forecast import OUTPUT, month_features


def create_app():
    app = Flask(__name__)
    model = joblib.load(OUTPUT / "model.joblib")

    @app.get("/check")
    def health_check():
        return jsonify(status="ok")

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        months = payload.get("months") if isinstance(payload, dict) else None
        if not isinstance(months, list) or not all(isinstance(month, str) for month in months):
            return jsonify(error="Provide a list of month strings."), 400
        try:
            features = month_features(months)
        except ValueError:
            return jsonify(error="Provide valid months such as 2025-01."), 400
        predictions, std = model.predict(features, return_std=True)
        return jsonify(predictions=[
            {"month": month, "mean": float(mean), "std": float(sigma)}
            for month, mean, sigma in zip(months, predictions, std)
        ])

    return app
