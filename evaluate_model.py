import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from feature_engineering import create_features


def evaluate_model(model_path, feature_path, csv_path, target_col):
    # Load model & features
    model = joblib.load(model_path)
    features = joblib.load(feature_path)

    # Load dataset

    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"])

    # Feature engineering
    df_feat = create_features(df)

    X = df_feat[features]
    y = df[target_col]

    # Prediction
    y_pred = model.predict(X)

    # Metrics
    mae = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2 = r2_score(y, y_pred)

    print(f"\n📊 Model Evaluation: {model_path}")
    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.3f}")

# Evaluate all models

evaluate_model(
    "temp_model.pkl",
    "temp_model_features.pkl",
    "weather_data.csv",
    "temperature_2m"
)

evaluate_model(
    "rain_model.pkl",
    "rain_model_features.pkl",
    "weather_data.csv",
    "precipitation"
)

evaluate_model(
    "wind_model.pkl",
    "wind_model_features.pkl",
    "weather_data.csv",
    "wind_speed_10m"
)

evaluate_model(
    "humidity_model.pkl",
    "humidity_model_features.pkl",
    "weather_data.csv",
    "relative_humidity_2m"
)
