from RF_model.data_fetcher import fetch_weather_data
from RF_model.feature_engineering import create_features
from RF_model.train_models import train_model, save_model

LAT, LON = 26.9124, 75.7873
START, END = "2024-01-01", "2024-12-31"

print("📥 Fetching weather data...")
df = fetch_weather_data(LAT, LON, START, END)

print("🧠 Creating features...")
df_feat = create_features(df)

print("🌡️ Training Temperature model...")
temp_model, temp_features = train_model(df_feat, "temperature_2m")
save_model(temp_model, temp_features, "temp_model")

print("🌧️ Training Rain model...")
rain_model, rain_features = train_model(df_feat, "precipitation")
save_model(rain_model, rain_features, "rain_model")

print("🌬️ Training Wind model...")
wind_model, wind_features = train_model(df_feat, "wind_speed_10m")
save_model(wind_model, wind_features, "wind_model")

print("💧 Training Humidity model...")
humidity_model, humidity_features = train_model(
    df_feat,
    "relative_humidity_2m"
)
save_model(humidity_model, humidity_features, "humidity_model")

print("✅ ALL models and feature files saved successfully")
