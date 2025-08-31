from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from dotenv import load_dotenv

from .config import BRONZE, DEFAULT_CITY, EXPECTED_COLUMNS
from .utils import logger, save_parquet
from .data_sources.openaq_client import fetch_measurements
from .data_sources.waqi_client import fetch_city_aqi

def synthesize(city: str, hours: int = 72) -> pd.DataFrame:
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    idx = pd.date_range(end=now, periods=hours, freq="H", tz="UTC")
    rng = np.random.default_rng(42)
    base = pd.DataFrame({"datetime": idx})
    base["city"] = city
    for col, mu, sigma in [
        ("pm25", 75, 20),
        ("pm10", 120, 30),
        ("no2", 40, 10),
        ("so2", 10, 3),
        ("o3", 30, 8),
        ("co", 0.7, 0.2),
    ]:
        daily = (np.sin(np.linspace(0, 3*np.pi, hours)) + 1) * (mu * 0.3)
        base[col] = np.clip(mu + daily + rng.normal(0, sigma, hours), 1e-3, None)
    base["temperature"] = 20 + 10*np.sin(np.linspace(0, 2*np.pi, hours)) + rng.normal(0, 1.5, hours)
    base["humidity"] = np.clip(60 + 20*np.cos(np.linspace(0, 2*np.pi, hours)) + rng.normal(0, 5, hours), 10, 95)
    base["wind_speed"] = np.clip(
    2 + 1.0*np.sin(np.linspace(0, 2*np.pi, int(hours))) + rng.normal(0, 0.7, hours),
    0.1, 10
)

    return base[EXPECTED_COLUMNS]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default=DEFAULT_CITY, type=str)
    parser.add_argument("--hours", default=72, type=int)
    parser.add_argument("--with-waqi", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    city = args.city
    hours = args.hours

    try:
        logger.info(f"Fetching OpenAQ measurements for {city} (last {hours}h)...")
        df = fetch_measurements(city=city, hours=hours)
        if df.empty:
            raise RuntimeError("OpenAQ returned empty results")
    except Exception as e:
        logger.warning(f"OpenAQ error: {e}. Falling back to synthetic data.")
        df = synthesize(city=city, hours=hours)

    if args.with_waqi:
        try:
            snap = fetch_city_aqi(city=city)
            df = df.sort_values("datetime")
            if not df.empty:
                df.iloc[-1] = df.iloc[-1].combine_first(snap.iloc[0])
        except Exception as e:
            logger.warning(f"WAQI augmentation skipped: {e}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = BRONZE / f"{city.lower().replace(' ','_')}_raw_{ts}.parquet"
    save_parquet(df, out_path)
    logger.info(f"Saved bronze dataset → {out_path} ({len(df)} rows)")

if __name__ == "__main__":
    main()
