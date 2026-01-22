import requests
import pandas as pd
from datetime import datetime
import time
import numpy as np

# ----------------------------
# Configuration
# ----------------------------
LAT, LON = 26.9124, 75.7873  # Jaipur
START_YEAR = 2014
END_YEAR = 2024  # 10 years
OUTPUT_CSV = "weather_10yr.csv"

# Variables to fetch (NO soil moisture)
HOURLY_VARS = [
    "temperature_2m",
    "precipitation",
    "relative_humidity_2m",
    "wind_speed_10m"
]

# ----------------------------
# Fetch data from Open-Meteo
# ----------------------------
def fetch_weather_data(lat, lon, start_date, end_date):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": HOURLY_VARS,
        "timezone": "auto"
    }

    for attempt in range(5):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            data = response.json()
            df = pd.DataFrame(data["hourly"])
            df["time"] = pd.to_datetime(df["time"])
            return df
        except Exception as e:
            print(f"❌ Error fetching {start_date} → {end_date}: {e}")
            time.sleep(5)

    return pd.DataFrame()

# ----------------------------
# Fetch data year by year
# ----------------------------
all_data = []

for year in range(START_YEAR, END_YEAR + 1):
    print(f"📥 Fetching weather data for {year}...")
    df_year = fetch_weather_data(
        LAT, LON,
        f"{year}-01-01",
        f"{year}-12-31"
    )
    if not df_year.empty:
        all_data.append(df_year)

# ----------------------------
# Combine all years
# ----------------------------
df_all = pd.concat(all_data, ignore_index=True)

# ----------------------------
# Feature Engineering (TIME FEATURES)
# ----------------------------
df_all["hour"] = df_all["time"].dt.hour
df_all["day"] = df_all["time"].dt.day
df_all["month"] = df_all["time"].dt.month
df_all["day_of_week"] = df_all["time"].dt.dayofweek

# ----------------------------
# Handle missing values
# ----------------------------
df_all = df_all.ffill().bfill()

# Ensure numeric columns
NUMERIC_COLS = HOURLY_VARS + ["hour", "day", "month", "day_of_week"]
df_all[NUMERIC_COLS] = df_all[NUMERIC_COLS].astype(float)

# ----------------------------
# Save final dataset
# ----------------------------
df_all.to_csv(OUTPUT_CSV, index=False)

print(f"\n✅ 10 years of clean weather data saved to {OUTPUT_CSV}")
print("\n📊 Columns:", df_all.columns.tolist())
print("\n🔍 Missing values check:\n", df_all.isna().sum())
print("\n🧪 Sample rows:\n", df_all.head())
