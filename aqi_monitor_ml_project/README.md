# Environmental Monitoring & Pollution Control — AQI Dashboard + ML Prediction

A production-grade Python project that ingests live air-quality data, persists it, engineers features, trains a forecasting model, and exposes both:
- A **Streamlit** dashboard for E2E visibility and ad‑hoc analysis.
- A **FastAPI** microservice for low-latency predictions (for IoT / frontend apps).

## Feature Set (TL;DR)
- Sources: **OpenAQ** (no key) + optional **AQICN (WAQI)** (requires `WAQI_TOKEN`)
- Storage: local `data/` lake (bronze → silver → gold in Parquet/CSV)
- ML: time-series regression to **forecast PM2.5** (next 6–24 hours) via **XGBoost** (fallback to RandomForest)
- MLOps: reproducible config, versioned artifacts, schema validation with **pydantic**
- Serving: **FastAPI** with `/predict`, `/health` + **Streamlit** dashboard
- Testing: unit tests for feature engineering

> Works offline with deterministic synthetic data if live API is unavailable.

---

## Quickstart

### 1) Python & deps
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) (Optional) API keys
Copy `.env.example` → `.env` and fill in your tokens (only if you want AQICN data):
```
WAQI_TOKEN=your_token_here
```

### 3) Ingest & Train
```bash
# Pull latest data (OpenAQ) and persist under data/bronze
python -m src.ingest --city "Delhi" --hours 72

# Build features & train model
python -m src.train --city "Delhi" --target "pm25" --horizon 6
```

### 4) Serve the model (API) **or** run the dashboard
```bash
# FastAPI (in one terminal)
uvicorn src.serve:app --host 0.0.0.0 --port 8000 --reload

# Streamlit (in another terminal)
streamlit run src/app.py
```

### 5) Predict via API
```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d '{
  "city": "Delhi", "horizon": 6
}'
```

---

## Project Structure
```
.
├── .env.example
├── README.md
├── requirements.txt
├── data/                  # lakehouse (bronze/silver/gold)
├── src/
│   ├── app.py             # Streamlit dashboard
│   ├── config.py          # central config + utility paths
│   ├── utils.py           # helpers (cache, logging, I/O)
│   ├── feature_engineering.py
│   ├── train.py           # training pipeline
│   ├── serve.py           # FastAPI serving
│   └── data_sources/
│       ├── openaq_client.py
│       └── waqi_client.py
└── tests/
    └── test_feature_engineering.py
```

---

## Notes
- If OpenAQ is rate-limited or unavailable, `ingest` auto-generates a realistic synthetic timeseries so the rest of the pipeline still works.
- Change model or horizon easily via CLI flags. Artifacts saved under `data/gold/models/`.
- Streamlit dashboard will automatically detect the latest model and recent data for the selected city.
