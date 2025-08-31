from __future__ import annotations
import os, requests, pandas as pd

BASE_URL = "https://api.waqi.info"

def fetch_city_aqi(city: str, token: str | None = None) -> pd.DataFrame:
    token = token or os.getenv("WAQI_TOKEN")
    if not token:
        raise RuntimeError("WAQI token not provided. Set WAQI_TOKEN in environment.")
    r = requests.get(f"{BASE_URL}/feed/{city}/", params={"token": token}, timeout=30)
    r.raise_for_status()
    j = r.json()
    if j.get("status") != "ok":
        raise RuntimeError(f"WAQI error: {j}")
    data = j["data"]
    pm25 = data.get("iaqi", {}).get("pm25", {}).get("v")
    pm10 = data.get("iaqi", {}).get("pm10", {}).get("v")
    no2  = data.get("iaqi", {}).get("no2", {}).get("v")
    so2  = data.get("iaqi", {}).get("so2", {}).get("v")
    o3   = data.get("iaqi", {}).get("o3", {}).get("v")
    co   = data.get("iaqi", {}).get("co", {}).get("v")
    t    = data.get("iaqi", {}).get("t", {}).get("v")
    h    = data.get("iaqi", {}).get("h", {}).get("v")
    w    = data.get("iaqi", {}).get("w", {}).get("v")

    df = pd.DataFrame([{
        "datetime": pd.to_datetime(data.get("time", {}).get("iso")),
        "city": data.get("city", {}).get("name", city),
        "pm25": pm25, "pm10": pm10, "no2": no2, "so2": so2, "o3": o3, "co": co,
        "temperature": t, "humidity": h, "wind_speed": w
    }])
    return df
