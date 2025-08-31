from __future__ import annotations
import argparse, joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from pathlib import Path

from .config import BRONZE, SILVER, GOLD, MODELS, DEFAULT_CITY, DEFAULT_HORIZON, DEFAULT_TARGET
from .utils import logger, latest_file, load_parquet, save_parquet, save_json
from .feature_engineering import build_feature_matrix

def load_latest_bronze(city: str) -> pd.DataFrame:
    f = latest_file(BRONZE, ".parquet")
    if not f or city.lower().replace(" ","_") not in f.name:
        f = latest_file(BRONZE, ".parquet")
    if not f:
        raise FileNotFoundError("No bronze dataset found. Run: python -m src.ingest")
    df = load_parquet(f)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df["city"] = df["city"].astype(str)
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default=DEFAULT_CITY, type=str)
    parser.add_argument("--target", default=DEFAULT_TARGET, type=str, choices=["pm25","pm10","no2","so2","o3","co"])
    parser.add_argument("--horizon", default=DEFAULT_HORIZON, type=int)
    args = parser.parse_args()

    city, target, horizon = args.city, args.target, args.horizon

    df = load_latest_bronze(city)
    X, y = build_feature_matrix(df, target=target, horizon=horizon)

    tscv = TimeSeriesSplit(n_splits=5)
    best_model = None
    best_mae = float("inf")
    fold_metrics = []

    candidates = {
        "xgb": Pipeline([
            ("scaler", StandardScaler(with_mean=False)),
            ("model", XGBRegressor(
                n_estimators=400, max_depth=6, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.8, objective="reg:squarederror",
                random_state=42
            ))
        ]),
        "rf": Pipeline([
            ("scaler", StandardScaler(with_mean=False)),
            ("model", RandomForestRegressor(
                n_estimators=400, max_depth=None, random_state=42, n_jobs=-1
            ))
        ])
    }

    for name, pipe in candidates.items():
        maes, r2s = [], []
        for train_idx, val_idx in tscv.split(X):
            Xtr, Xv = X.iloc[train_idx], X.iloc[val_idx]
            ytr, yv = y.iloc[train_idx], y.iloc[val_idx]
            pipe.fit(Xtr, ytr)
            preds = pipe.predict(Xv)
            maes.append(mean_absolute_error(yv, preds))
            r2s.append(r2_score(yv, preds))
        mae_m = float(np.mean(maes))
        r2_m = float(np.mean(r2s))
        fold_metrics.append({"model": name, "mae": mae_m, "r2": r2_m})
        if mae_m < best_mae:
            best_mae = mae_m
            best_model = (name, pipe)

    best_name, best_pipe = best_model
    best_pipe.fit(X, y)

    art_dir = MODELS / f"{city.lower().replace(' ','_')}_{target}_h{horizon}"
    art_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, art_dir / "model.joblib")
    save_parquet(pd.concat([X, y], axis=1), SILVER / f"{city.lower().replace(' ','_')}_{target}_h{horizon}_features.parquet")
    save_json({
        "city": city, "target": target, "horizon": horizon,
        "best_model": best_name, "cv": fold_metrics
    }, art_dir / "metadata.json")

    logger.info(f"Training complete. Best={best_name} MAE={best_mae:.2f}. Artifacts → {art_dir}")

if __name__ == "__main__":
    main()
