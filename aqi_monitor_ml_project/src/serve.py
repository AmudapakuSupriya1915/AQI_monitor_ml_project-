from __future__ import annotations
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib

from .config import MODELS, BRONZE, DEFAULT_CITY, DEFAULT_TARGET, DEFAULT_HORIZON
from .utils import latest_file, load_parquet
from .feature_engineering import build_feature_matrix

app = FastAPI(title="AQI Predictor", version="1.0.0")

class PredictRequest(BaseModel):
    city: str = Field(default=DEFAULT_CITY)
    target: str = Field(default=DEFAULT_TARGET)
    horizon: int = Field(default=DEFAULT_HORIZON, ge=1, le=48)

@app.get("/health")
def health():
    return {"status": "ok"}

def load_model(city: str, target: str, horizon: int):
    from pathlib import Path
    p = MODELS / f"{city.lower().replace(' ','_')}_{target}_h{horizon}" / "model.joblib"
    if not p.exists():
        raise FileNotFoundError("Model not trained yet for this config.")
    return joblib.load(p)

@app.post("/predict")
def predict(req: PredictRequest):
    f = latest_file(BRONZE, ".parquet")
    if not f or req.city.lower().replace(" ","_") not in f.name:
        f = latest_file(BRONZE, ".parquet")
    if not f:
        raise HTTPException(status_code=400, detail="No data. Run ingest first.")
    df = load_parquet(f)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    X, _ = build_feature_matrix(df, target=req.target, horizon=req.horizon)
    if X.empty:
        raise HTTPException(status_code=400, detail="Insufficient data after feature engineering.")
    model = load_model(req.city, req.target, req.horizon)
    pred = float(model.predict(X.tail(1))[0])
    ts = df["datetime"].max()
    return {"city": req.city, "target": req.target, "horizon": req.horizon, "as_of": ts.isoformat(), "prediction": pred}
