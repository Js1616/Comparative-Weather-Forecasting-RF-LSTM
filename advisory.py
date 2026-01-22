def crop_advisory(df, crop_stage):
    avg_soil = df["soil_moisture_0_to_1cm"].mean()
    rain = df["rain_pred"].sum()

    advice = []

    if avg_soil < 0.2 and rain < 5:
        advice.append("💧 Irrigation Required")

    else:
        advice.append("✅ Soil Moisture Adequate")

    if df["wind_pred"].max() > 30:
        advice.append("⚠️ Avoid spraying")

    if crop_stage == "flowering" and df["temp_pred"].max() > 35:
        advice.append("🔥 Heat stress risk")

    avg_humidity = df["humidity_pred"].mean()

    if avg_humidity > 80:
        advice.append("🦠 High disease risk due to humidity")

    if avg_humidity < 35:
        advice.append("💧 Consider light irrigation / mulching")

    return advice
