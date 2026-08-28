# API — Model Deployment

Turns the trained, recalibrated model into a live HTTP endpoint. This is the piece that turns "a model in a notebook" into "a model someone can actually call from their own system."

## Setup
```bash
pip install fastapi uvicorn joblib
```

## Run
```bash
cd 05_api
uvicorn app:app --reload --port 8000
```
Requires `generalization_calibrated_model.pkl` and `generalization_scaler.pkl` to already exist in `01_python/` (produced by running the training script — Step 9).

## Test it
```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"features": [0.15, 0.18, 2.1, 9.2, 0.35, 0.05, 0.5, 1.2, 1800, 0.42, 0.96, 0.98, 3.3, 0.11, 0.76, 0.32]}'
```
Or open `http://127.0.0.1:8000/docs` in a browser for an interactive Swagger UI — Power BI, Postman, or any client can hit this endpoint directly.

## What this demonstrates
Model deployment as a callable service, not just a notebook artifact — the piece most portfolio projects skip entirely.
