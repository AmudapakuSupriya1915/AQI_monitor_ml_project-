from __future__ import annotations
import pandas as pd
import numpy as np

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["hour"] = d["datetime"].dt.hour
    d["dayofweek"] = d["datetime"].dt.dayofweek
    d["is_weekend"] = d["dayofweek"].isin([5,6]).astype(int)
    return d

def add_lags_and_rolling(df: pd.DataFrame, target: str = "pm25", max_lag: int = 24) -> pd.DataFrame:
    d = df.copy().sort_values("datetime")
    for lag in [1, 2, 3, 6, 12, 24]:
        if lag <= max_lag:
            d[f"{target}_lag{lag}"] = d[target].shift(lag)
    for win in [3, 6, 12, 24]:
        d[f"{target}_rollmean_{win}"] = d[target].rolling(win).mean()
        d[f"{target}_rollstd_{win}"] = d[target].rolling(win).std()
    return d

def build_feature_matrix(df: pd.DataFrame, target: str = "pm25", horizon: int = 6):
    d = df.copy()
    d["y_target"] = d[target].shift(-horizon)
    d = add_time_features(d)
    d = add_lags_and_rolling(d, target=target, max_lag=24)
    d = d.dropna().reset_index(drop=True)
    features = d.drop(columns=["y_target", "datetime"])
    y = d["y_target"]
    num_cols = features.select_dtypes(include=[np.number]).columns
    X = features[num_cols]
    return X, y
