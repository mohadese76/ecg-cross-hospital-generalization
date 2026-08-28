"""
Minimal FastAPI endpoint serving the recalibrated ECG anomaly-detection model
from the generalization project.

DESIGN NOTE (important, explain this if asked in an interview or by a
client): this endpoint expects an already-computed FEATURE VECTOR, not a
raw 187-sample ECG signal. In a real production system, feature extraction
(classical stats, RQA, entropy, the physics-informed residual) would live
in a shared library used by both the training script and this API, so the
exact same code computes features at train time and serve time — that is
what prevents "training/serving skew", one of the most common real-world
sources of a model behaving differently in production than in testing.
For this portfolio version, the feature-computation functions already
exist in 01_python/generalization_test.py; wiring them in here is a
natural next step, noted at the bottom of this file.

Run locally:
    pip install fastapi uvicorn joblib
    uvicorn app:app --reload --port 8000

Then test with:
    curl -X POST http://127.0.0.1:8000/predict \
         -H "Content-Type: application/json" \
         -d '{"features": [0.15, 0.18, 2.1, 9.2, 0.35, 0.05, 0.5, 1.2, 1800,
                            0.42, 0.96, 0.98, 3.3, 0.11, 0.76, 0.32]}'
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os

app = FastAPI(
    title="ECG Anomaly Detection API — Cross-Hospital Generalization Model",
    description=(
        "Serves the RandomForest model from the cross-hospital generalization "
        "project, recalibrated on a small slice of target-domain (MIT-BIH) data. "
        "Expects a pre-computed feature vector matching the 'Full "
        "(+ Physics-informed)' feature set from the training pipeline."
    ),
    version="1.0.0",
)

MODEL_DIR = os.environ.get("MODEL_DIR", "../01_python")

# The order MUST exactly match the columns of `full_features` in the
# training script (classical -> RQA -> entropy -> physics-informed).
FEATURE_NAMES = [
    "mean", "std", "skew", "kurtosis", "max", "min", "range",
    "dominant_freq", "spectral_energy",
    "RR", "DET", "LAM", "ENTR",
    "sample_entropy", "permutation_entropy",
    "fhn_model_residual",
]

try:
    model = joblib.load(os.path.join(MODEL_DIR, "generalization_calibrated_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "generalization_scaler.pkl"))
except FileNotFoundError:
    model, scaler = None, None  # allows the API to start even before training has run


class PredictRequest(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=len(FEATURE_NAMES),
        max_length=len(FEATURE_NAMES),
        description=f"Feature vector in this exact order: {FEATURE_NAMES}",
    )


class PredictResponse(BaseModel):
    probability_abnormal: float
    predicted_label: str
    threshold_used: float = 0.5


@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "model not loaded — run the training script first",
        "expected_features": FEATURE_NAMES,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run 01_python/generalization_test.py first "
                   "to produce generalization_calibrated_model.pkl and "
                   "generalization_scaler.pkl.",
        )
    X = np.array(request.features).reshape(1, -1)
    X_scaled = scaler.transform(X)
    proba = model.predict_proba(X_scaled)[0, 1]
    return PredictResponse(
        probability_abnormal=float(proba),
        predicted_label="Abnormal" if proba >= 0.5 else "Normal",
    )


# ----------------------------------------------------------------------------
# Natural next steps (say these out loud in a portfolio video/interview —
# knowing what's missing for production is as valuable as what's built):
# 1. Import the actual feature-extraction functions from
#    01_python/generalization_test.py so this endpoint can accept a raw
#    187-sample signal directly, not a pre-computed vector.
# 2. Add input validation for out-of-range feature values.
# 3. Add request logging + a /metrics endpoint for basic drift monitoring
#    in production (see the calibration-drift discussion in the README).
# 4. Containerize with Docker for deployment portability.
# ----------------------------------------------------------------------------
