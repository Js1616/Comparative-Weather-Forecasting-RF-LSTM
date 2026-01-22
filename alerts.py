def generate_alerts(df):
    alerts = []

    if df["rain_pred"].max() > 50:
        alerts.append("🚨 High Rainfall Alert")

    if df["wind_pred"].max() > 40:
        alerts.append("⚠️ High Wind Alert")

    if df["temp_pred"].max() > 40:
        alerts.append("🔥 Heatwave Alert")

    if df["humidity_pred"].max() > 85:
        alerts.append("⚠️ High Humidity – Disease Risk")

    if df["humidity_pred"].min() < 30:
        alerts.append("⚠️ Low Humidity – Crop Stress Risk")

    return alerts
