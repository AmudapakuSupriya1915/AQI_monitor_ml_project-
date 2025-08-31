import streamlit as st
import pandas as pd
import joblib
import os
from src.data_sources.openaq_client import fetch_measurements

st.set_page_config(page_title="AQI Monitor", page_icon="🌫️", layout="wide")

st.title("🌫️ Delhi AQI Monitor & Forecast")

city = st.text_input("Enter city name:", "Delhi")
hours = st.slider("Hours of history", 24, 168, 72)
horizon = st.slider("Forecast horizon (hours)", 1, 24, 6)

if st.button("Fetch & Predict"):
    try:
        st.info(f"Fetching last {hours} hours of AQI data for {city}...")
        df = fetch_measurements(city, hours=hours)
        st.write("### Recent Data", df.tail(10))

        # Load trained model
        model_path = f"data/gold/models/{city.lower()}_pm25_h{horizon}"
        if not os.path.exists(model_path):
            st.error("No trained model found. Run training pipeline first.")
        else:
            model = joblib.load(os.path.join(model_path, "model.pkl"))
            X = df.drop(columns=["datetime"]).iloc[-horizon:]
            preds = model.predict(X)

            st.success(f"Predicted PM2.5 for next {horizon} hours:")
            forecast_df = pd.DataFrame({"Hour": range(1, horizon + 1), "PM2.5": preds})
            st.table(forecast_df)

    except Exception as e:
        st.error(f"Error: {e}")
