import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
from tensorflow.keras.models import load_model

from sklearn.metrics import f1_score, confusion_matrix
# =============================
# CONFIG
# =============================
CSV_PATH = "weather_10yr.csv"
SEQ_LEN = 24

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
# Load data
# =============================
df = pd.read_csv(CSV_PATH)
df["time"] = pd.to_datetime(df["time"])
df_raw = df.copy()

# =============================
# Load scalers
# =============================
feature_scalers = joblib.load("../lstm_feature_scalers.pkl")

y_temp_scaler = joblib.load("y_temperature_2m_scaler.save")
y_wind_scaler = joblib.load("y_wind_speed_10m_scaler.save")
y_rain_amt_scaler = joblib.load("y_rain_amount_scaler.save")

# =============================
# Load models
# =============================
temp_model = load_model("../temperature_2m_lstm.h5", compile=False)
wind_model = load_model("../wind_speed_10m_lstm.h5", compile=False)

rain_flag_model = load_model("../rain_flag_lstm.h5", compile=False)
rain_amount_model = load_model("../rain_amount_lstm.h5", compile=False)


# =============================
# Scale features
# =============================
for f in FEATURES:
    df[f] = feature_scalers[f].transform(df[[f]])

X_scaled = df[FEATURES].values.astype(np.float32)

# =============================
# Sequence builder
# =============================
def create_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

# =============================
# Results storage
# =============================
results = []

# =====================================================
# 🌡️ Temperature Evaluation
# =====================================================
print("\nEvaluating temperature_2m LSTM...")

y_temp_raw = df_raw["temperature_2m"].values.reshape(-1, 1)
y_temp_scaled = y_temp_scaler.transform(y_temp_raw)

X_seq, y_seq = create_sequences(X_scaled, y_temp_scaled, SEQ_LEN)
split = int(0.8 * len(X_seq))

X_test = X_seq[split:]
y_test = y_temp_raw[SEQ_LEN + split:]

y_pred_scaled = temp_model.predict(X_test)
y_pred = y_temp_scaler.inverse_transform(y_pred_scaled)

results.append({
    "Target": "temperature_2m",
    "MAE": round(mean_absolute_error(y_test, y_pred), 3),
    "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 3),
    "R2": round(r2_score(y_test, y_pred), 3)
})

plt.figure(figsize=(12, 4))
plt.plot(y_test[:200], label="Actual")
plt.plot(y_pred[:200], label="Predicted")
plt.title("temperature_2m - Actual vs Predicted")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("temperature_2m_actual_vs_predicted.png")
plt.show()
plt.close()

# =====================================================
# 🌬️ Wind Speed Evaluation
# =====================================================
print("\nEvaluating wind_speed_10m LSTM...")

y_wind_raw = df_raw["wind_speed_10m"].values.reshape(-1, 1)
y_wind_scaled = y_wind_scaler.transform(y_wind_raw)

X_seq, y_seq = create_sequences(X_scaled, y_wind_scaled, SEQ_LEN)
X_test = X_seq[split:]
y_test = y_wind_raw[SEQ_LEN + split:]

y_pred_scaled = wind_model.predict(X_test)
y_pred = y_wind_scaler.inverse_transform(y_pred_scaled)

results.append({
    "Target": "wind_speed_10m",
    "MAE": round(mean_absolute_error(y_test, y_pred), 3),
    "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 3),
    "R2": round(r2_score(y_test, y_pred), 3)
})

plt.figure(figsize=(12, 4))
plt.plot(y_test[:200], label="Actual")
plt.plot(y_pred[:200], label="Predicted")
plt.title("wind_speed_10m - Actual vs Predicted")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("wind_speed_10m_actual_vs_predicted.png")
plt.show()
plt.close()

# =====================================================
# 🌧️ Precipitation Evaluation (CORRECT)
# =====================================================
print("\nEvaluating precipitation LSTM (two-stage)...")

rain_flag_true = (df_raw["precipitation"] > 0.1).astype(int).values.reshape(-1, 1)

X_seq, y_seq = create_sequences(X_scaled, rain_flag_true, SEQ_LEN)
X_test = X_seq[split:]
y_flag_test = rain_flag_true[SEQ_LEN + split:]

rain_flag_pred = (rain_flag_model.predict(X_test) > 0.5).astype(int)

flag_acc = accuracy_score(y_flag_test, rain_flag_pred)

# Rain amount (only rainy samples)
rainy_idx = y_flag_test.flatten() == 1
y_rain_true = df_raw["precipitation"].values[SEQ_LEN + split:][rainy_idx]

if rainy_idx.sum() > 0:
    r_log_pred = rain_amount_model.predict(X_test[rainy_idx])
    r_pred = np.expm1(y_rain_amt_scaler.inverse_transform(r_log_pred))

    rmse_rain = np.sqrt(mean_squared_error(y_rain_true, r_pred))
else:
    rmse_rain = np.nan

results.append({
    "Target": "precipitation",
    "MAE": "N/A",
    "RMSE": round(float(rmse_rain), 3),
    "R2": "N/A",
    "Rain_Accuracy": round(flag_acc, 3)
})

# =====================================================
# 🌧️ Rain Occurrence Plot (RECOMMENDED)
# =====================================================
plt.figure(figsize=(12, 4))

# Take first 200 samples for visualization
actual_rain_flag = y_flag_test.flatten()[:200]
pred_rain_flag = rain_flag_pred.flatten()[:200]

plt.step(
    range(len(actual_rain_flag)),
    actual_rain_flag,
    where="post",
    label="Actual Rain (0/1)",
    linewidth=2
)

plt.step(
    range(len(pred_rain_flag)),
    pred_rain_flag,
    where="post",
    label="Predicted Rain (0/1)",
    linewidth=2
)

plt.title("Precipitation Occurrence - Actual vs Predicted")
plt.xlabel("Hour Index")
plt.ylabel("Rain Occurrence")
plt.yticks([0, 1])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("precipitation_occurrence_actual_vs_predicted.png")
plt.show()
plt.close()

# =====================================================
# 💧 Relative Humidity (Naive baseline)
# =====================================================
plt.figure(figsize=(12, 4))
humidity_actual = df_raw["relative_humidity_2m"].values[-200:]
humidity_pred = np.roll(humidity_actual, 1)
humidity_pred[0] = humidity_actual[0]

plt.plot(humidity_actual, label="Actual")
plt.plot(humidity_pred, label="Predicted (Naive)")
plt.title("Relative Humidity - Actual vs Predicted")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("relative_humidity_actual_vs_predicted.png")
plt.show()
plt.close()

# =====================================================
# Summary
# =====================================================
eval_df = pd.DataFrame(results)
print("\n✅ LSTM Model Evaluation Summary\n")
print(eval_df)

from sklearn.metrics import f1_score, confusion_matrix

y_flag_test
rain_flag_pred_prob = rain_flag_model.predict(X_test)

# Convert probabilities → binary using chosen threshold
THRESHOLD = 0.5  # will tune later
rain_flag_pred = (rain_flag_pred_prob > THRESHOLD).astype(int)

# Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_flag_test.flatten(),
    rain_flag_pred.flatten()
).ravel()

# Metrics
POD = tp / (tp + fn + 1e-8)   # Probability of Detection (Recall)
FAR = fp / (tp + fp + 1e-8)   # False Alarm Ratio
CSI = tp / (tp + fp + fn + 1e-8)
F1  = f1_score(y_flag_test, rain_flag_pred)

print("\n🌧️ Advanced Precipitation Metrics")
print(f"F1-score : {F1:.3f}")
print(f"POD      : {POD:.3f}")
print(f"FAR      : {FAR:.3f}")
print(f"CSI      : {CSI:.3f}")


thresholds = np.arange(0.1, 0.9, 0.05)

best_thr, best_csi = 0.5, -1

for thr in thresholds:
    preds = (rain_flag_pred_prob > thr).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_flag_test.flatten(),
        preds.flatten()
    ).ravel()

    csi = tp / (tp + fp + fn + 1e-8)

    if csi > best_csi:
        best_csi = csi
        best_thr = thr

print(f"\n✅ Best Threshold: {best_thr:.2f}")
print(f"✅ Best CSI     : {best_csi:.3f}")

rain_flag_pred = (rain_flag_pred_prob > best_thr).astype(int)
