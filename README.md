# 🌦️ Weather Forecasting System  
### Random Forest vs LSTM (ML vs Deep Learning)

A comparative **weather forecasting and decision-support system** built using  
**Random Forest (Machine Learning)** and **LSTM (Deep Learning)** models.

This project analyzes **which model performs better for different weather
parameters**, while also generating **alerts & advisories** and visualizing
**actual vs predicted trends**.

📌 **Data Source:** Historical weather data fetched from **Open-Meteo API**

---

## 🎯 Objective

- Compare **Random Forest vs LSTM** for weather forecasting
- Evaluate performance across:
  - Temperature
  - Wind speed
  - Humidity
  - Rain / precipitation
- Understand **tabular ML vs time-series DL behavior**
- Build a practical system with **alerts & advisories**

---

## 🔍 Model Comparison Overview

| Aspect | Random Forest (RF) | LSTM |
|-----|------------------|------|
| Model Type | Ensemble ML | Recurrent Neural Network |
| Data Handling | Tabular features | Sequential time-series |
| Temporal Dependency | ❌ Limited | ✅ Strong |
| Training Time | Fast | Slower |
| Interpretability | High | Low |
| Best Use Case | Structured weather data | Long-term temporal patterns |

---

## 🌡️ Parameter-wise Performance Comparison

### 🌡️ Temperature Forecasting (2m)

| Metric | Random Forest | LSTM |
|-----|-------------|------|
| MAE | 0.51 | **0.48** |
| RMSE | 0.70 | 0.741 |
| R² | **0.992** | 0.991 |
| Verdict | Excellent | Excellent |

✅ **Both models perform extremely well**, with RF slightly more stable.

---

### 💨 Wind Speed Forecasting (10m)

| Metric | Random Forest | LSTM |
|-----|-------------|------|
| MAE | 1.66 | **1.509** |
| RMSE | 2.30 | **2.202** |
| R² | 0.759 | **0.766** |
| Verdict | Good | **Better temporal learning** |

✅ LSTM captures wind variability slightly better.

---

### 💧 Humidity Forecasting

| Metric | Random Forest |
|-----|-------------|
| MAE | 2.49 |
| RMSE | 3.67 |
| R² | **0.981** |

⚠️ LSTM not used here due to strong tabular performance of RF.

---

### 🌧️ Rain / Precipitation Forecasting

#### 🌳 Random Forest (Regression)

| Metric | Value |
|-----|------|
| MAE | 0.06 |
| RMSE | 0.33 |
| R² | 0.680 |

#### 🔁 LSTM (Classification + Thresholding)

| Metric | Value |
|-----|------|
| Accuracy | **0.953** |
| F1-score | 0.191 |
| POD | 0.109 |
| FAR | 0.248 |
| CSI | 0.106 |
| Best Threshold | **0.20** |
| Best CSI | **0.325** |

📌 **Insight:**  
- RF works well for **rain amount estimation**
- LSTM is better suited for **rain occurrence detection**, but suffers from
  **class imbalance**

---

## ⚠️ Alerts & Advisory System (Common for Both Models)

Predicted outputs are used to generate:

- 🌡️ Heat / cold alerts
- 🌧️ Heavy rainfall warnings
- 💨 High wind alerts
- 💧 Humidity discomfort advisories

🎯 Makes the system **practical & application-ready**

---

## 📈 Model Evaluation & Visualizations

- Actual vs Predicted plots for:
  - Temperature
  - Wind speed
  - Humidity
  - Rain
- Helps analyze:
  - Overfitting vs underfitting
  - Seasonal trends
  - Model stability

Graphs are saved as `.png` for reports & analysis.

---

## 🧠 Key Insights from RF vs LSTM Comparison

- 🌳 **Random Forest**
  - Best for temperature & humidity
  - Fast training, high interpretability
  - Strong baseline model

- 🔁 **LSTM**
  - Better for wind & precipitation trends
  - Captures temporal dependencies
  - Sensitive to class imbalance in rain prediction

📌 **Hybrid approach works best for weather forecasting**

---

## 🛠️ Tech Stack

- Python  
- Scikit-learn  
- TensorFlow / Keras  
- NumPy, Pandas  
- Matplotlib  
- Open-Meteo API  

---

## 🚀 Future Improvements

- RF + LSTM ensemble model
- SHAP-based explainability
- Real-time forecasting dashboard
- Improved precipitation recall handling imbalance

---
