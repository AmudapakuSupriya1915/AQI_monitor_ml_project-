from __future__ import annotations
from pathlib import Path

# Centralized paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
MODELS = GOLD / "models"

for p in (DATA, BRONZE, SILVER, GOLD, MODELS):
    p.mkdir(parents=True, exist_ok=True)

DEFAULT_CITY = "Delhi"
DEFAULT_TARGET = "pm25"
DEFAULT_HORIZON = 6  # hours ahead

# Basic schema for expected columns (time-series index + air metrics)
EXPECTED_COLUMNS = [
    "datetime", "city", "pm25", "pm10", "no2", "so2", "o3", "co", "temperature",
    "humidity", "wind_speed"
]
