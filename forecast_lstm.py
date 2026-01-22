import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from tensorflow.keras.models import load_model
import joblib
import requests

# =============================
# Display settings
# =============================
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

# =============================
# Config
# =============================
SEQ_LEN = 24
LAT, LON = 26.9124, 75.7873  # Jaipur

FEATURES = [
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "relative_humidity_2m",
    "hour",
    "day",
    "month",
    "day_of_week"
]

# =============================
# Load models
# =============================
from tensorflow.keras.models import load_model

temp_model = load_model("../temperature_2m_lstm.h5", compile=False)
wind_model = load_model("../wind_speed_10m_lstm.h5", compile=False)

rain_flag_model = load_model("../rain_flag_lstm.h5", compile=False)
rain_amount_model = load_model("../rain_amount_lstm.h5", compile=False)

# =============================
# Load scalers
# =============================
feature_scalers = joblib.load("../lstm_feature_scalers.pkl")

y_temp = joblib.load("y_temperature_2m_scaler.save")
y_wind = joblib.load("y_wind_speed_10m_scaler.save")
y_rain_amt = joblib.load("y_rain_amount_scaler.save")

# =============================
# Fetch last 24h real weather
# =============================
def fetch_last_24h_weather():
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": [
            "temperature_2m",
            "precipitation",
            "relative_humidity_2m",
            "wind_speed_10m"
        ],
        "past_days": 1,
        "timezone": "auto"
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])

    df["hour"] = df["time"].dt.hour
    df["day"] = df["time"].dt.day
    df["month"] = df["time"].dt.month
    df["day_of_week"] = df["time"].dt.dayofweek

    return df.tail(SEQ_LEN).reset_index(drop=True)

# =============================
# Forecast function
# =============================
def forecast_weather_lstm(hours=24):
    now = datetime.now()
    last_seq = fetch_last_24h_weather()

    results = []

    for i in range(hours):
        X = last_seq[FEATURES].copy()

        # Scale features
        for f in FEATURES:
            X[[f]] = feature_scalers[f].transform(X[[f]])

        X = X.values.reshape(1, SEQ_LEN, len(FEATURES))

        # -------------------------
        # Temperature prediction
        # -------------------------
        t_scaled = temp_model.predict(X, verbose=0)[0][0]
        t = float(y_temp.inverse_transform([[t_scaled]])[0][0])
        t = float(np.clip(t, -10, 50))

        # -------------------------
        # Precipitation prediction (FIXED)
        # -------------------------
        rain_prob = rain_flag_model.predict(X, verbose=0)[0][0]

        if rain_prob > 0.5:
            r_log = rain_amount_model.predict(X, verbose=0)[0][0]
            r = float(np.expm1(
                y_rain_amt.inverse_transform([[r_log]])[0][0]
            ))
        else:
            r = 0.0

        r = float(max(r, 0.0))  # final safety clamp

        # -------------------------
        # Wind prediction
        # -------------------------
        w_scaled = wind_model.predict(X, verbose=0)[0][0]
        w = float(y_wind.inverse_transform([[w_scaled]])[0][0])
        w = float(max(w, 0.0))

        # -------------------------
        # Relative humidity (heuristic)
        # -------------------------
        rh = float(np.clip(
            last_seq["relative_humidity_2m"].iloc[-1] + np.random.normal(0, 3),
            30, 90
        ))

        ts = now + timedelta(hours=i + 1)

        results.append({
            "time": ts,
            "temperature_2m (°C)": round(t, 2),
            "precipitation (mm)": round(r, 2),
            "wind_speed_10m (m/s)": round(w, 2),
            "relative_humidity_2m (%)": round(rh, 2)
        })

        # Update sequence
        new_row = {
            "temperature_2m": t,
            "precipitation": r,
            "wind_speed_10m": w,
            "relative_humidity_2m": rh,
            "hour": ts.hour,
            "day": ts.day,
            "month": ts.month,
            "day_of_week": ts.weekday()
        }

        last_seq = pd.concat([last_seq, pd.DataFrame([new_row])], ignore_index=True).iloc[1:]

    return pd.DataFrame(results)

# =============================
# Test run
# =============================
if __name__ == "__main__":
    df = forecast_weather_lstm(24)
    print("\n🌤️ 24-Hour Weather Forecast for Jaipur\n")
    print(df.head(10))
