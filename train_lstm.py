import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
import joblib



# =============================
# CONFIG
# =============================
CSV_PATH = "weather_10yr.csv"
SEQ_LENGTH = 24
EPOCHS = 20
BATCH_SIZE = 64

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
# Scale INPUT features
# =============================
feature_scalers = {}
for f in FEATURES:
    scaler = MinMaxScaler()
    df[f] = scaler.fit_transform(df[[f]])
    feature_scalers[f] = scaler

joblib.dump(feature_scalers, "../lstm_feature_scalers.pkl")
print("✅ Saved lstm_feature_scalers.pkl")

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
# Helper: build LSTM
# =============================
def build_lstm():
    model = Sequential([
        LSTM(64, input_shape=(SEQ_LENGTH, len(FEATURES))),
        Dropout(0.2),
        Dense(1)
    ])
    return model

# =====================================================
# 1️⃣ Temperature model (UNCHANGED)
# =====================================================
print("\n🚀 Training temperature LSTM")

y_temp_raw = df_raw["temperature_2m"].values.reshape(-1, 1)
y_temp_scaler = MinMaxScaler()
y_temp = y_temp_scaler.fit_transform(y_temp_raw)

joblib.dump(y_temp_scaler, "y_temperature_2m_scaler.save")

X_seq, y_seq = create_sequences(X_scaled, y_temp, SEQ_LENGTH)

split = int(0.8 * len(X_seq))
X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

temp_model = build_lstm()
temp_model.compile(optimizer="adam", loss="mse")

temp_model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
    verbose=1
)

temp_model.save("temperature_2m_lstm.h5")
print("✅ Saved temperature_2m_lstm.h5")

# =====================================================
# 2️⃣ Wind speed model (UNCHANGED)
# =====================================================
print("\n🚀 Training wind speed LSTM")

y_wind_raw = df_raw["wind_speed_10m"].values.reshape(-1, 1)
y_wind_scaler = MinMaxScaler()
y_wind = y_wind_scaler.fit_transform(y_wind_raw)

joblib.dump(y_wind_scaler, "y_wind_speed_10m_scaler.save")

X_seq, y_seq = create_sequences(X_scaled, y_wind, SEQ_LENGTH)

X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

wind_model = build_lstm()
wind_model.compile(optimizer="adam", loss="mse")

wind_model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
    verbose=1
)

wind_model.save("wind_speed_10m_lstm.h5")
print("✅ Saved wind_speed_10m_lstm.h5")

# =====================================================
# 3️⃣ Precipitation — STAGE 1 (Rain / No Rain)
# =====================================================
print("\n🌧️ Training rain FLAG LSTM")

rain_flag = (df_raw["precipitation"] > 0.1).astype(int).values.reshape(-1, 1)

X_seq, y_seq = create_sequences(X_scaled, rain_flag, SEQ_LENGTH)

X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

rain_flag_model = build_lstm()
rain_flag_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

rain_flag_model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
    verbose=1
)

rain_flag_model.save("rain_flag_lstm.h5")
print("✅ Saved rain_flag_lstm.h5")

# =====================================================
# 4️⃣ Precipitation — STAGE 2 (Rain Amount)
# =====================================================
print("\n🌧️ Training rain AMOUNT LSTM")

rainy_idx = df_raw["precipitation"] > 0.1

rain_amt_raw = np.log1p(df_raw.loc[rainy_idx, "precipitation"]).values.reshape(-1, 1)
y_rain_scaler = MinMaxScaler()
rain_amt = y_rain_scaler.fit_transform(rain_amt_raw)

joblib.dump(y_rain_scaler, "y_rain_amount_scaler.save")

X_rain = X_scaled[rainy_idx.values]

X_seq, y_seq = create_sequences(X_rain, rain_amt, SEQ_LENGTH)

split = int(0.8 * len(X_seq))
X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

rain_amt_model = build_lstm()
rain_amt_model.compile(optimizer="adam", loss="mse")

rain_amt_model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
    verbose=1
)

rain_amt_model.save("rain_amount_lstm.h5")
print("✅ Saved rain_amount_lstm.h5")

print("\n🎉 ALL MODELS TRAINED SUCCESSFULLY")
