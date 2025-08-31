import pandas as pd
from datetime import datetime, timezone
from src.feature_engineering import build_feature_matrix

def test_build_feature_matrix_basic():
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    idx = pd.date_range(end=now, periods=48, freq="H", tz="UTC")
    df = pd.DataFrame({
        "datetime": idx,
        "city": "Test",
        "pm25": range(48),
        "pm10": range(1,49),
        "no2": range(2,50),
        "so2": range(3,51),
        "o3": range(4,52),
        "co": [0.5]*48,
        "temperature": [25]*48,
        "humidity": [60]*48,
        "wind_speed": [2.5]*48,
    })
    X, y = build_feature_matrix(df, target="pm25", horizon=6)
    assert not X.empty and not y.empty and len(X) == len(y)
