import joblib
import pandas as pd
import numpy as np
from RF_model.feature_engineering import create_features
from datetime import datetime, timedelta

import warnings
warnings.filterwarnings(
    "ignore",
    message="X has feature names, but DecisionTreeRegressor was fitted without feature names"
)

# Load trained models & features

temp_model = joblib.load("temp_model.pkl")
temp_features = joblib.load("temp_model_features.pkl")

rain_model = joblib.load("rain_model.pkl")
rain_features = joblib.load("rain_model_features.pkl")

wind_model = joblib.load("wind_model.pkl")
wind_features = joblib.load("wind_model_features.pkl")

humidity_model = joblib.load("humidity_model.pkl")
humidity_features = joblib.load("humidity_model_features.pkl")



# STEP 1️⃣ — Uncertainty Function

def predict_with_uncertainty(model, X):
    """
    Returns mean prediction and uncertainty (std deviation)
    """
    all_tree_preds = np.array([
        tree.predict(X) for tree in model.estimators_
    ])

    mean_pred = all_tree_preds.mean(axis=0)
    uncertainty = all_tree_preds.std(axis=0)

    return mean_pred, uncertainty



# STEP 3️⃣ — Human-friendly confidence label

def confidence_label(uncertainty, threshold):
    if uncertainty < threshold:
        return "High"
    elif uncertainty < threshold * 2:
        return "Medium"
    else:
        return "Low"



# Forecast Function

def forecast_weather(lat, lon, days):
    future = []
    start_time = datetime.now()

    # Hourly future data
    for i in range(days * 24):
        future.append({
            "time": start_time + timedelta(hours=i),
            "relative_humidity_2m": 50,
            "soil_moisture_0_to_1cm": 0.25,
            "precipitation": 0,
            "wind_speed_10m": 5,
            "temperature_2m": 0
        })

    df_future = pd.DataFrame(future)

    # Feature engineering (hour, day, month)
    df_feat = create_features(df_future)


    # Feature alignment

    def prepare_features(df_feat, features_list):
        df = df_feat.copy()
        for col in features_list:
            if col not in df.columns:
                df[col] = 0
        return df[features_list]

    temp_X = prepare_features(df_feat, temp_features)
    rain_X = prepare_features(df_feat, rain_features)
    wind_X = prepare_features(df_feat, wind_features)
    humidity_X = prepare_features(df_feat, humidity_features)


    # Predictions WITH uncertainty

    temp_mean, temp_unc = predict_with_uncertainty(temp_model, temp_X)
    rain_mean, rain_unc = predict_with_uncertainty(rain_model, rain_X)
    wind_mean, wind_unc = predict_with_uncertainty(wind_model, wind_X)

    df_future["temp_pred"] = temp_mean
    df_future["temp_uncertainty"] = temp_unc

    df_future["rain_pred"] = rain_mean
    df_future["rain_uncertainty"] = rain_unc

    df_future["wind_pred"] = wind_mean
    df_future["wind_uncertainty"] = wind_unc

    humidity_mean, humidity_unc = predict_with_uncertainty(
        humidity_model,
        humidity_X
    )

    df_future["humidity_pred"] = humidity_mean
    df_future["humidity_uncertainty"] = humidity_unc




    # Confidence Labels

    df_future["temp_confidence"] = df_future["temp_uncertainty"].apply(
        lambda x: confidence_label(x, 1.5)
    )

    df_future["rain_confidence"] = df_future["rain_uncertainty"].apply(
        lambda x: confidence_label(x, 2)
    )

    df_future["wind_confidence"] = df_future["wind_uncertainty"].apply(
        lambda x: confidence_label(x, 1)
    )

    df_future["humidity_confidence"] = df_future["humidity_uncertainty"].apply(
        lambda x: confidence_label(x, 5)
    )

    return df_future
