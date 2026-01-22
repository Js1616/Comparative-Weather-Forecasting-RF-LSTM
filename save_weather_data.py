from RF_model.data_fetcher import fetch_weather_data

# Location (Jaipur)
LAT, LON = 26.9124, 75.7873
START, END = "2024-01-01", "2024-12-31"

# Fetch historical data
df = fetch_weather_data(LAT, LON, START, END)

# Save to CSV
df.to_csv("weather_data.csv", index=False)

print("✅ weather_data.csv saved successfully")
