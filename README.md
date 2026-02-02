# Prophet-vs-ARIMA-vs-Neural-Network
Implementation and Comparative Analysis of Advanced Time Series Forecasting Models(Prophet vs ARIMA vs Neural Network)

# 📈 Time Series Forecasting: SARIMA vs Prophet vs LSTM

## 📌 Project Overview

This project demonstrates **end-to-end time series forecasting** using **synthetic daily data** with multiple seasonal patterns.
Three different forecasting approaches are implemented and compared:

* **Statistical Model**: SARIMA
* **Additive Model**: Facebook Prophet
* **Deep Learning Model**: LSTM (Long Short-Term Memory)

The goal is to **compare traditional, modern, and deep learning methods** using standard evaluation metrics and visual analysis.

---

## 🧠 Key Objectives

* Generate realistic **synthetic time series data**
* Perform **train-test split (80/20)** while preserving time order
* Implement and tune:

  * SARIMA (with Auto ARIMA)
  * Prophet (with cross-validation & hyperparameter tuning)
  * LSTM (sequence-to-sequence forecasting)
* Evaluate models using:

  * RMSE
  * MAE
  * MAPE
* Visualize and compare forecasts
* Identify the **best-performing model**

---

## 🗂 Dataset Description

The dataset is **synthetically generated** for 3 years (daily frequency) and includes:

### Components

* 📈 **Trend** – Linear upward trend
* 📆 **Yearly Seasonality**
* 📅 **Monthly Seasonality**
* 📊 **Weekly Seasonality**
* 🎲 **Random Noise**

### Columns

| Column Name         | Description                |
| ------------------- | -------------------------- |
| Value               | Final combined time series |
| Trend               | Linear trend component     |
| Yearly_Seasonality  | Yearly sinusoidal pattern  |
| Monthly_Seasonality | Monthly cycle              |
| Weekly_Seasonality  | Weekly cycle               |
| Noise               | Gaussian noise             |

---

## 🛠 Tech Stack

* **Python**
* **NumPy / Pandas**
* **Matplotlib**
* **Statsmodels**
* **pmdarima**
* **Facebook Prophet**
* **Scikit-learn**
* **TensorFlow / Keras**

---

## ⚙️ Models Implemented

### 1️⃣ SARIMA

* Auto-tuned using `auto_arima`
* Captures short-term seasonality (weekly)
* Linear statistical approach

### 2️⃣ Prophet

* Handles multiple seasonalities naturally
* Tuned using cross-validation
* Robust to trend changes

### 3️⃣ LSTM

* Sequence-to-sequence deep learning model
* Uses 30 past days to predict next 7 days
* Learns non-linear temporal dependencies

---

## 📊 Evaluation Metrics

Each model is evaluated on the **test dataset** using:

* **RMSE (Root Mean Squared Error)**
* **MAE (Mean Absolute Error)**
* **MAPE (Mean Absolute Percentage Error)**

---

## 🏆 Model Performance Comparison

| Model    | RMSE       | MAE        | MAPE       |
| -------- | ---------- | ---------- | ---------- |
| SARIMA   | 32.742     | 25.388     | 4.386%     |
| Prophet  | 17.337     | 14.562     | 2.543%     |
| **LSTM** | **17.286** | **13.779** | **2.447%** |

✅ **Best Model: LSTM**
Closely followed by Prophet.

---

## 📈 Visualizations

* Synthetic time series with individual components
* Train vs Test split
* Forecast vs Actual (for each model)
* Combined comparison plot of all models

These plots clearly show that **LSTM and Prophet track the actual values much better than SARIMA**.

---

## 🔍 Key Insights

* SARIMA struggles with **multiple seasonalities**
* Prophet handles seasonality and trend changes effectively
* LSTM performs best due to:

  * Non-linear learning capability
  * Memory of long-term dependencies
* Deep learning and modern forecasting models outperform classical methods for complex data

---

## 🚀 Future Improvements

* Add **multivariate features**
* Experiment with:

  * Stacked / Bidirectional LSTMs
  * GRU models
* Use **real-world datasets**
* Try **hybrid or ensemble models**

---

## ▶️ How to Run

```bash
pip install numpy pandas matplotlib scikit-learn statsmodels pmdarima prophet tensorflow
python cjr_project_Final.py
```

---

## 📌 Author

**YOGAKRISHNAN**
Aspiring Data Scientist | AI & ML Enthusiast
Focused on practical, real-world modeling

---


