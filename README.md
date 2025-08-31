# 🌍 Air Quality Monitoring & Prediction (Delhi AQI)

A machine learning powered **Air Quality Index (AQI) Monitoring and Forecasting** system.  
It integrates with the **OpenAQ API** to fetch real-time pollution data for Delhi (or any city/coordinates), processes it, and provides insights and predictions through a **Streamlit dashboard**.

---

## 🚀 Features
- 📡 **Live AQI Data Fetching** via [OpenAQ API](https://docs.openaq.org/)
- 📊 **Interactive Dashboard** built with [Streamlit](https://streamlit.io/)
- 🧠 **Machine Learning Model** trained to forecast AQI trends
- ⚡ **Modular Codebase** (clean `src/` structure for easy extension)
- 🔄 **City/Coordinate Based Queries** (works beyond Delhi if API supports)

---

## 🗂️ Project Structure
```
aqi_monitor_ml_project/
│── src/
│   ├── data_sources/        # OpenAQ API client & data loaders
│   ├── preprocessing/       # Data cleaning & feature engineering
│   ├── models/              # ML training & prediction scripts
│   ├── streamlit_app.py     # Streamlit dashboard entry point
│── models/                  # Trained model artifacts (saved after training)
│── notebooks/               # Experiments & EDA
│── requirements.txt         # Python dependencies
│── README.md                # Project documentation
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository
```bash
git clone https://github.com/yourusername/aqi_monitor_ml_project.git
cd aqi_monitor_ml_project
```

### 2️⃣ Create and activate virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate      # On Windows
source .venv/bin/activate   # On Linux/Mac
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

---

## 📡 Fetching Data
The project uses **OpenAQ API v3**.  
You can customize location in `src/data_sources/openaq_client.py`.

---

## 🧠 Training the Model
Before predictions, train the AQI forecasting model:

```bash
python src/train_model.py
```

This will:
- Download latest AQI data  
- Train a regression model (default: RandomForest)  
- Save model file in `models/`

---

## 📊 Running the Streamlit Dashboard
After training is complete, launch the dashboard:

```bash
streamlit run src/streamlit_app.py
```

Open your browser at: **http://localhost:8501**

---

## 🔮 Example Output
- Current AQI trends in Delhi
- Visual charts for pollutants (PM2.5, PM10, NO2, etc.)
- Predicted AQI for upcoming hours
- Alerts if AQI crosses safe thresholds

---

## 🛠️ Tech Stack
- **Python 3.9+**
- **Pandas, NumPy** – data handling
- **Scikit-learn** – ML training
- **Streamlit** – dashboard
- **Requests** – OpenAQ API client

---

## 📌 Future Improvements
- ✅ Add support for **multiple cities**  
- ✅ Deploy on **Streamlit Cloud / AWS / Heroku**  
- 🔔 Push **alerts/notifications** when AQI crosses danger levels  
- 🤖 Try **deep learning models** (LSTMs for time series prediction)

---

## 🤝 Contributing
Pull requests are welcome! Please open an issue first to discuss proposed changes.

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for details.

---

✨ *Monitoring air today, for a healthier tomorrow.*  
