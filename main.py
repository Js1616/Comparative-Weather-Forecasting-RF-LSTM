from RF_model.forecast import forecast_weather
from RF_model.alerts import generate_alerts
from RF_model.advisory import crop_advisory

LAT, LON = 26.9124, 75.7873
CROP_STAGE = "vegetative"

forecast_7 = forecast_weather(LAT, LON, 7)

alerts = generate_alerts(forecast_7)
advice = crop_advisory(forecast_7, CROP_STAGE)

print("\n🌦️ 7-Day Forecast Ready")
print("\n🚨 Alerts:")
for a in alerts:
    print("-", a)

print("\n🌱 Crop Advisory:")
for a in advice:
    print("-", a)

forecast = forecast_weather(28.6, 77.2, 7)

# Show next 24 hours
hourly_24 = forecast.iloc[:24]

print("\n⏰ Next 24 Hours Forecast")
print(hourly_24[["time", "temp_pred", "rain_pred", "wind_pred"]])


def daily_forecast(df):
    df["date"] = df["time"].dt.date

    daily = df.groupby("date").agg({
        "temp_pred": "mean",
        "rain_pred": "sum",
        "wind_pred": "max"
    }).reset_index()

    return daily


daily_1 = daily_forecast(forecast).head(1)

print("\n📅 1-Day Forecast")
print(daily_1)


daily_7 = daily_forecast(forecast).head(7)

print("\n📅 7-Day Forecast")
print(daily_7)


forecast_14 = forecast_weather(28.6, 77.2, 14)

daily_14 = daily_forecast(forecast_14)

print("\n📅 14-Day Forecast")
print(daily_14)


forecast_7 = forecast_weather(26.9124, 75.7873, 7)


print(forecast_7[[
    "time",
    "temp_pred", "temp_confidence",
    "rain_pred", "rain_confidence",
    "wind_pred",
    "humidity_pred", "humidity_confidence"
]].head())
