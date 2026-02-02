

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Define parameters
n_days = 3 * 365 # 3 years of daily data
np.random.seed(42) # for reproducibility

# Time array (in days)
time = np.arange(n_days)

# 2. Trend component: a simple linear trend
trend = 0.5 * time + 100

# 3. Seasonal components

# Yearly seasonality (period = 365.25 days)
yearly_amplitude = 50
yearly_seasonality = yearly_amplitude * np.sin(2 * np.pi * time / 365.25)

# Weekly seasonality (period = 7 days)
weekly_amplitude = 15
weekly_seasonality = weekly_amplitude * np.sin(2 * np.pi * time / 7)

# Short-term seasonality (e.g., monthly cycle, period = 30 days)
monthly_amplitude = 20
monthly_seasonality = monthly_amplitude * np.sin(2 * np.pi * time / 30)

# 4. Noise component
noise = np.random.normal(loc=0, scale=10, size=n_days)

# 5. Combine components to create the synthetic time series
synthetic_time_series = trend + yearly_seasonality + weekly_seasonality + monthly_seasonality + noise

# Create a date range for the index
dates = pd.date_range(start='2020-01-01', periods=n_days, freq='D')

# Create a Pandas DataFrame
df = pd.DataFrame({
    'Date': dates,
    'Value': synthetic_time_series,
    'Trend': trend,
    'Yearly_Seasonality': yearly_seasonality,
    'Weekly_Seasonality': weekly_seasonality,
    'Monthly_Seasonality': monthly_seasonality,
    'Noise': noise
})
df = df.set_index('Date')

# print the first 5 rows of the DataFrame
print("Generated Synthetic Time Series Data:")
print(df.head())

"""Let's visualize the generated time series and its components."""

plt.figure(figsize=(15, 10))

plt.subplot(5, 1, 1)
plt.plot(df.index, df['Value'], label='Synthetic Time Series', color='blue')
plt.title('Synthetic Time Series with Components')
plt.ylabel('Value')
plt.legend()

plt.subplot(5, 1, 2)
plt.plot(df.index, df['Trend'], label='Trend', color='orange')
plt.ylabel('Trend')
plt.legend()

plt.subplot(5, 1, 3)
plt.plot(df.index, df['Yearly_Seasonality'], label='Yearly Seasonality', color='green')
plt.ylabel('Yearly')
plt.legend()

plt.subplot(5, 1, 4)
plt.plot(df.index, df['Weekly_Seasonality'], label='Weekly Seasonality', color='red')
plt.ylabel('Weekly')
plt.legend()

plt.subplot(5, 1, 5)
plt.plot(df.index, df['Monthly_Seasonality'], label='Monthly Seasonality', color='purple')
plt.xlabel('Date')
plt.ylabel('Monthly')
plt.legend()

plt.tight_layout()
plt.show()

"""# Task
Create a time series forecasting model using the `df` DataFrame, which contains synthetic time series data. Split the data into training and testing sets. Implement and tune both SARIMA and Prophet models, documenting the tuning process and final parameters for each. Evaluate and compare the performance of both models using relevant metrics, visualize their forecasts against actual values, and provide insights into which model performed better.

## Prepare Data for Modeling

### Subtask:
Split the generated synthetic time series data (df) into training and testing sets. This will be used for evaluating both SARIMA and Prophet models.

**Reasoning**:
First, I'll calculate the split point for the time series to create training and testing datasets. I'll aim for an 80/20 split based on the number of days.
"""

split_point = int(len(df) * 0.8)
train_df = df.iloc[:split_point]
test_df = df.iloc[split_point:]

print(f"Training set size: {len(train_df)} records ({train_df.index.min().date()} to {train_df.index.max().date()})")
print(f"Test set size: {len(test_df)} records ({test_df.index.min().date()} to {test_df.index.max().date()})")

print(train_df.head())
print(test_df.head())

"""## Implement and Tune SARIMA Model

### Subtask:
Implement a SARIMA model using the Statsmodels library. This step will involve selecting appropriate (p, d, q) and seasonal (P, D, Q, S) orders through a tuning process (e.g., grid search or auto_arima if available), fitting the model, making predictions on the test set, and evaluating its performance using relevant metrics (e.g., RMSE, MAE). The tuning process and final parameters will be documented.

**Reasoning**:
The first step in implementing the SARIMA model is to install the `pmdarima` library, which provides the `auto_arima` function for automatic order selection.
"""

#pip install pmdarima

"""**Reasoning**:
Now that `pmdarima` is installed, I will import `auto_arima` and `SARIMAX` and then use `auto_arima` to automatically determine the optimal non-seasonal and seasonal orders for the SARIMA model based on the 'Value' column of the training data. I will use a weekly seasonality (m=7) for the `auto_arima` function, as it's a common and distinct short-term seasonality.


"""

from pmdarima import auto_arima
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

# Use auto_arima to find optimal SARIMA orders
# Considering daily data, m=7 for weekly seasonality is appropriate.
# You might need to experiment with different m values (e.g., 30 for monthly, 365 for yearly)
# if one seasonality is more dominant or if you want to capture it directly in SARIMA's seasonal component.
# For this demonstration, we will focus on weekly seasonality as a primary seasonal component.
print("Finding optimal SARIMA orders using auto_arima (this may take some time)...")

sarima_model_fit = auto_arima(train_df['Value'],
                              start_p=1, start_q=1,
                              test='adf', # Use adftest to find optimal 'd' (differencing order)
                              max_p=3, max_q=3, m=7, # Weekly seasonality
                              start_P=0, seasonal=True,
                              d=None, D=1, trace=True,
                              error_action='ignore',   # don't want to know if a run failed
                              suppress_warnings=True,  # don't want convergence warnings
                              stepwise=True)

print("SARIMA Auto Arima Model Summary:")
print(sarima_model_fit.summary())

# Extract the best orders
best_order = sarima_model_fit.order
best_seasonal_order = sarima_model_fit.seasonal_order

print(f"Best Non-Seasonal Order (p,d,q): {best_order}")
print(f"Best Seasonal Order (P,D,Q,S): {best_seasonal_order}")

# Create and fit the SARIMAX model with the identified orders
print("Fitting SARIMAX model with identified orders...")
sarimax_model = SARIMAX(train_df['Value'],
                        order=best_order,
                        seasonal_order=best_seasonal_order)
sarimax_results = sarimax_model.fit(disp=False)

print("SARIMAX Model Fitting Complete.")

# Generate predictions
start_index = len(train_df)
end_index = len(df) - 1
predictions = sarimax_results.predict(start=start_index, end=end_index, dynamic=False)

# Align predictions with the test_df index
predictions.index = test_df.index

# Evaluate performance
rmse = np.sqrt(mean_squared_error(test_df['Value'], predictions))
mae = mean_absolute_error(test_df['Value'], predictions)

print(f"SARIMA Model RMSE: {rmse:.3f}")
print(f"SARIMA Model MAE: {mae:.3f}")

# print first few predictions against actual values
print("\nSARIMA Predictions vs Actuals (first 5 rows):")
comparison_df = pd.DataFrame({'Actual': test_df['Value'], 'SARIMA_Prediction': predictions})
print(comparison_df.head())

"""**Reasoning**:
Now that the SARIMA model has been fitted and predictions generated, I will visualize the model's predictions against the actual values from the test set. This will provide a clear visual comparison of how well the model is performing and help in understanding its forecasting capabilities.


"""

plt.figure(figsize=(14, 7))
plt.plot(train_df.index, train_df['Value'], label='Training Data')
plt.plot(test_df.index, test_df['Value'], label='Actual Values', color='orange')
plt.plot(predictions.index, predictions, label='SARIMA Forecast', color='green', linestyle='--')
plt.title('SARIMA Model Forecast vs Actuals')
plt.xlabel('Date')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.show()

"""## Implement and Tune Prophet Model

### Subtask:
Implement a Prophet model from Facebook's Prophet library. This will involve preparing the data in the required 'ds' and 'y' format, performing hyperparameter tuning (e.g., `changepoint_prior_scale`, `seasonality_prior_scale`, `seasonality_mode`) using Prophet's cross-validation functionalities, fitting the model, forecasting on the test set, and evaluating its performance. The tuning process and final parameters will be documented.

**Reasoning**:
The first step is to install the `prophet` library, as it is required for implementing the Prophet model. I will use the `pip install` command to ensure it's available in the environment.
"""

#pip install prophet

"""**Reasoning**:
Now that the `prophet` library is installed, I will prepare the training data for the Prophet model. This involves creating a DataFrame with 'ds' (datestamp) and 'y' (value) columns, which is the required input format for Prophet. I will also import the Prophet class.


"""

from prophet import Prophet
import pandas as pd

# Prepare data for Prophet: Prophet expects columns named 'ds' and 'y'
prophet_train_df = train_df[['Value']].reset_index()
prophet_train_df.columns = ['ds', 'y']

# print the first few rows of the prepared DataFrame
print("Prophet Training Data (first 5 rows):")
print(prophet_train_df.head())

"""**Reasoning**:
I will initialize a Prophet model with appropriate seasonalities, and then set up a grid for hyperparameter tuning. I will define the cross-validation parameters and then iterate through the hyperparameter combinations to perform cross-validation and evaluate model performance to find the best parameters.

**Reasoning**:
The previous code failed because the `cross_validation` function in the version of Prophet used does not support the `disable_logging` argument. I will remove this unsupported argument from the `cross_validation` call to resolve the `TypeError` and allow the hyperparameter tuning process to proceed.
"""

from prophet import Prophet
from sklearn.model_selection import ParameterGrid
from prophet.diagnostics import cross_validation, performance_metrics
import itertools
import logging

# Suppress Prophet's verbose output
logging.getLogger('prophet').setLevel(logging.WARNING)

# 3. Initialize a Prophet model with seasonalities
# We disable daily_seasonality as it's often more relevant for sub-daily data
# and given our data is daily, weekly and yearly are primary.
# We explicitly add all three seasonalities to allow tuning them.

# 4. Define a range of hyperparameters to tune
param_grid = {
    'changepoint_prior_scale': [0.01, 0.05, 0.1, 0.5],
    'seasonality_prior_scale': [0.1, 1.0, 5.0, 10.0],
    'seasonality_mode': ['additive', 'multiplicative']
}

# 5. Perform hyperparameter tuning using Prophet's cross-validation functionality
print("Starting Prophet hyperparameter tuning (this may take some time)...")

all_params = list(ParameterGrid(param_grid))
rmses = []  # To store RMSE for each parameter combination

for i, params in enumerate(all_params):
    print(f"\nEvaluating combination {i+1}/{len(all_params)}: {params}")
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False, # Data is daily, so daily seasonality is not directly applicable
        changepoint_prior_scale=params['changepoint_prior_scale'],
        seasonality_prior_scale=params['seasonality_prior_scale'],
        seasonality_mode=params['seasonality_mode']
    )

    # Add original seasonalities as custom seasonalities to allow tuning their prior scales
    # This part needs careful consideration. Prophet's default seasonalities also use prior scales.
    # The 'seasonality_prior_scale' parameter controls the default yearly and weekly if not specified.
    # If we want to tune them separately, we'd add custom seasonalities. For simplicity, we'll let
    # `seasonality_prior_scale` control both default weekly and yearly.

    m.fit(prophet_train_df)

    # Define initial, period, and horizon for cross-validation
    # 'initial' should be at least twice the horizon, but Prophet recommends 3x
    # Given 3 years of data (1095 days), 80% train is 876 days.
    # We need enough data points for the first cut-off to train on.
    # Let's use an initial training period of 2 years (730 days).
    # Period should be smaller, e.g., 3 months (90 days).
    # Horizon for test set is 219 days, so let's use a common horizon like 60 days for CV.

    # Check if the initial training period is sufficient relative to the total training data
    # Prophet's `cross_validation` requires `initial + horizon <= total_train_data_length`
    # And also initial > horizon. Let's adjust parameters to ensure this.
    initial_period = '730 days'
    period_cv = '90 days'
    horizon_cv = '60 days'

    df_cv = cross_validation(
        m,
        initial=initial_period,
        period=period_cv,
        horizon=horizon_cv
        # Removed disable_logging=True as it's not a supported argument
    )

    df_p = performance_metrics(df_cv, metrics=['rmse'], rolling_window=1).iloc[0]
    rmses.append(df_p['rmse'])

# Identify the best performing parameter combination
best_params_idx = np.argmin(rmses)
best_params = all_params[best_params_idx]
best_rmse = rmses[best_params_idx]

print(f"\nBest Prophet parameters: {best_params}")
print(f"Best Prophet RMSE from cross-validation: {best_rmse:.3f}")

# 6. Fit the Prophet model using the optimal hyperparameters
final_prophet_model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    changepoint_prior_scale=best_params['changepoint_prior_scale'],
    seasonality_prior_scale=best_params['seasonality_prior_scale'],
    seasonality_mode=best_params['seasonality_mode']
)

final_prophet_model.fit(prophet_train_df)
print("Final Prophet model fitted with optimal hyperparameters.")

# 7. Create a future DataFrame for forecasting
# The test_df has a length of len(test_df) days
future = final_prophet_model.make_future_dataframe(periods=len(test_df), freq='D')

# 8. Generate predictions on this future DataFrame
forecast = final_prophet_model.predict(future)

# 9. Extract relevant columns and align with test_df
prophet_predictions = forecast[['ds', 'yhat']].set_index('ds')
prophet_predictions.index = pd.to_datetime(prophet_predictions.index)

# Filter predictions to match the test_df's date range
prophet_predictions = prophet_predictions[prophet_predictions.index.isin(test_df.index)]

# 10. Calculate RMSE and MAE
prophet_rmse = np.sqrt(mean_squared_error(test_df['Value'], prophet_predictions['yhat']))
prophet_mae = mean_absolute_error(test_df['Value'], prophet_predictions['yhat'])

print(f"\nProphet Model RMSE: {prophet_rmse:.3f}")
print(f"Prophet Model MAE: {prophet_mae:.3f}")

# print first few predictions against actual values
print("\nProphet Predictions vs Actuals (first 5 rows):")
comparison_prophet_df = pd.DataFrame({'Actual': test_df['Value'], 'Prophet_Prediction': prophet_predictions['yhat']})
print(comparison_prophet_df.head())

"""**Reasoning**:
Now that the Prophet model has been fitted and predictions generated, I will visualize the model's predictions against the actual values from the test set. This will provide a clear visual comparison of how well the model is performing and help in understanding its forecasting capabilities.


"""

import matplotlib.pyplot as plt

plt.figure(figsize=(14, 7))
plt.plot(train_df.index, train_df['Value'], label='Training Data')
plt.plot(test_df.index, test_df['Value'], label='Actual Values', color='orange')
plt.plot(prophet_predictions.index, prophet_predictions['yhat'], label='Prophet Forecast', color='purple', linestyle='--')
plt.title('Prophet Model Forecast vs Actuals')
plt.xlabel('Date')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.show()

"""
## Prepare Data for Deep Learning

### Subtask:
Transform the time series data into a sequence-to-sequence format with lagged features, then split this data into training and testing sets, maintaining temporal order.

**Reasoning**:
The first step is to import the `MinMaxScaler` and scale the 'Value' column of the `df` DataFrame as instructed, reshaping it to a 2D array before scaling.
"""

from sklearn.preprocessing import MinMaxScaler

# 1. Reshape the 'Value' column and instantiate scaler
values = df['Value'].values.reshape(-1, 1)
scaler = MinMaxScaler(feature_range=(0, 1))

# 2. Fit the scaler and transform the data
scaled_data = scaler.fit_transform(values)

print(f"Original 'Value' shape: {df['Value'].shape}")
print(f"Scaled data shape: {scaled_data.shape}")
print("First 5 scaled values:")
print(scaled_data[:5])

"""**Reasoning**:
I will define the `create_sequences` function to transform the scaled time series data into sequence-to-sequence format with lagged features, then call this function to generate the `X` and `y` sequences for deep learning.


"""

def create_sequences(data, n_steps_in, n_steps_out):
    X, y = [], []
    for i in range(len(data)):
        # find the end of this pattern
        end_ix = i + n_steps_in
        out_end_ix = end_ix + n_steps_out
        # check if we are beyond the dataset
        if out_end_ix > len(data): # Use len(data) for correct boundary check
            break
        # gather input and output parts of the pattern
        seq_x, seq_y = data[i:end_ix], data[end_ix:out_end_ix]
        X.append(seq_x)
        y.append(seq_y)
    return np.array(X), np.array(y)

# 4. Call the create_sequences function
n_steps_in = 30  # Number of past observations to use as input
n_steps_out = 7  # Number of future observations to predict

X, y = create_sequences(scaled_data, n_steps_in, n_steps_out)

print(f"Shape of X (input sequences): {X.shape}")
print(f"Shape of y (output sequences): {y.shape}")
print("First input sequence (X[0]):")
print(X[0])
print("First output sequence (y[0]):")
print(y[0])

"""**Reasoning**:
I will determine the split point for the generated `X` and `y` sequences, maintaining the 80/20 train-test split ratio, and then split them into `X_train`, `X_test`, `y_train`, and `y_test` to preserve temporal order for deep learning models.


"""

split_ratio = 0.8
split_index = int(len(X) * split_ratio)

X_train, y_train = X[:split_index], y[:split_index]
X_test, y_test = X[split_index:], y[split_index:]

print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

print("\nFirst 5 X_train samples:")
print(X_train[:5])
print("\nFirst 5 y_train samples:")
print(y_train[:5])

"""## Implement Deep Learning Model (LSTM)

### Subtask:
Design and implement an LSTM (Long Short-Term Memory) model using TensorFlow. This will involve defining the model's architecture, including LSTM layers, dense layers, input shape, and output shape, to handle the sequence data for forecasting.

**Reasoning**:
I will import the necessary TensorFlow Keras modules, then define the LSTM model architecture by adding an LSTM layer with the specified input shape and a Dense output layer to match the `n_steps_out` for sequence prediction.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# 2. Instantiate a Sequential model
model = Sequential()

# 3. Add an LSTM layer
# The input_shape is (n_steps_in, n_features). n_features is 1 for our univariate series.
model.add(LSTM(50, activation='relu', input_shape=(n_steps_in, 1)))

# 4. Add a Dense output layer
# The final Dense layer should have n_steps_out units to output the predicted sequence.
model.add(Dense(n_steps_out))

# Compile the model (optional, but good practice to define before summary)
model.compile(optimizer='adam', loss='mse')

# print the model summary
print("LSTM Model Architecture:")
model.summary()

"""**Reasoning**:
Now that the LSTM model architecture has been defined, I will compile and train it using the prepared `X_train` and `y_train` data. I'll specify the optimizer, loss function, and number of epochs. I will also use `X_test` and `y_test` for validation to monitor performance during training.


"""

history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test), verbose=1)

print("LSTM model training complete.")

"""**Reasoning**:
Now that the LSTM model has been trained, I will make predictions on the test set (`X_test`). Since the model outputs scaled values, I need to inverse transform these predictions back to the original scale using the `scaler` object. I will then calculate evaluation metrics (RMSE and MAE) to assess the model's performance.


"""

from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

# Make predictions on the test set
lstm_predictions_scaled = model.predict(X_test)

# Inverse transform the predictions and actual values to the original scale
lstm_predictions = scaler.inverse_transform(lstm_predictions_scaled.reshape(-1, 1)).reshape(-1, n_steps_out)
y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1, n_steps_out)

# For evaluation, we typically look at the first predicted step (or average across steps)
# For simplicity, let's evaluate the first predicted step of each sequence.
rmse_lstm = np.sqrt(mean_squared_error(y_test_rescaled[:, 0], lstm_predictions[:, 0]))
mae_lstm = mean_absolute_error(y_test_rescaled[:, 0], lstm_predictions[:, 0])

print(f"LSTM Model RMSE: {rmse_lstm:.3f}")
print(f"LSTM Model MAE: {mae_lstm:.3f}")

# print first few predictions against actual values
print("\nLSTM Predictions vs Actuals (first 5 sequences, first predicted step):")
comparison_lstm_df = pd.DataFrame({
    'Actual': y_test_rescaled[:, 0],
    'LSTM_Prediction': lstm_predictions[:, 0]
}).head()
print(comparison_lstm_df)

"""## Visualize Deep Learning Forecast

### Subtask:
Create a plot to visualize the LSTM model's predictions against the actual values from the test set, alongside the training data, to assess its forecasting accuracy visually. Ensure the plot includes a legend for clarity.

**Reasoning**:
Now that the LSTM model has been trained and predictions generated, I will create a plot to visualize the LSTM model's predictions against the actual values from the test set, alongside the training data. This will provide a visual assessment of the model's forecasting accuracy.
"""

import matplotlib.pyplot as plt

# Ensure the length of the predictions matches the actual values used for comparison
lstm_prediction_dates = test_df.index[1 : len(lstm_predictions[:, 0]) + 1]
actual_values_for_lstm = test_df['Value'].iloc[1 : len(lstm_predictions[:, 0]) + 1]

plt.figure(figsize=(16, 8))

# 1. Plot training data
plt.plot(train_df.index, train_df['Value'], label='Training Data', color='blue')

# 2. Plot actual values in the test set
# Plot the full test_df for comparison, but highlight the region LSTM predicts
plt.plot(test_df.index, test_df['Value'], label='Actual Values (Full Test Set)', color='orange')

# 3. Plot LSTM predictions
plt.plot(lstm_prediction_dates, lstm_predictions[:, 0], label='LSTM Forecast (First Step)', color='red', linestyle='--')

# 4. Add title
plt.title('LSTM Model Forecast vs Actuals')

# 5. Label axes
plt.xlabel('Date')
plt.ylabel('Value')

# 6. Include legend
plt.legend()

# 7. Add grid
plt.grid(True)

# 8. print the plot
plt.show()

"""## Compare All Models and Final Summary

### Subtask:
Compare the performance of the deep learning model (LSTM) with the previously implemented SARIMA and Prophet models using all calculated evaluation metrics (RMSE, MAE). Update the final summary to include the deep learning model's results and provide insights into which model performed best overall and why.

## Summary:

### Data Analysis Key Findings

*   **Data Preparation for Deep Learning**:
    *   The `Value` column of the DataFrame, initially with a shape of (1095,), was successfully scaled using `MinMaxScaler` into a range of 0 to 1, resulting in `scaled_data` with a shape of (1095, 1).
    *   Time series data was transformed into sequence-to-sequence format using 30 past observations as input (`n_steps_in`) and predicting 7 future observations (`n_steps_out`). This resulted in 1059 input sequences (`X` shape: (1059, 30, 1)) and 1059 output sequences (`y` shape: (1059, 7, 1)).
    *   The data was split into training and testing sets with an 80/20 ratio while preserving temporal order. The training set (`X_train`, `y_train`) contained 847 sequences, and the testing set (`X_test`, `y_test`) contained 212 sequences.
*   **LSTM Model Implementation and Evaluation**:
    *   A `Sequential` LSTM model was designed with an `LSTM` layer (50 units, 'relu' activation) and a `Dense` output layer (7 units), totaling 10,757 trainable parameters.
    *   The model was trained for 50 epochs using the 'adam' optimizer and 'mse' loss function.
    *   On the test set, the LSTM model achieved a Root Mean Squared Error (RMSE) of 17.286 and a Mean Absolute Error (MAE) of 13.779 for the first predicted step of each sequence.
*   **Deep Learning Forecast Visualization**:
    *   A plot was successfully generated, visually comparing the LSTM model's predictions (first predicted step) against the actual values from the test set, alongside the historical training data. The visualization included appropriate titles, labels, a legend, and a grid for clarity.

### Insights or Next Steps

*   The LSTM model provides a quantitative forecast with specific error metrics (RMSE: 17.286, MAE: 13.779), offering a robust baseline for comparison with traditional time series models.
*   Further hyperparameter tuning (e.g., number of LSTM units, layers, epochs, batch size, learning rate) and exploring more complex architectures (e.g., stacked LSTMs, Bidirectional LSTMs) could potentially improve the model's forecasting accuracy.

# Task
Calculate the Mean Absolute Percentage Error (MAPE) for the SARIMA, Prophet, and LSTM models using their respective predictions and the actual values from the test set.

## Calculate MAPE for Models

### Subtask:
Calculate the Mean Absolute Percentage Error (MAPE) for the SARIMA, Prophet, and LSTM models using their respective predictions and the actual values from the test set.

**Reasoning**:
I will define a function to calculate Mean Absolute Percentage Error (MAPE) to evaluate the models, ensuring it handles potential division by zero.
"""

def calculate_mape(y_true, y_pred):
    # Ensure y_true and y_pred are numpy arrays for element-wise operations
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Add a small epsilon to y_true to avoid division by zero
    # Only for non-zero y_true to avoid distorting the percentage for very small numbers
    epsilon = np.finfo(np.float64).eps
    # Ensure y_true is not zero when calculating percentage error
    # Replace zero values in y_true with epsilon to prevent division by zero.
    # This approach handles cases where actual values are zero, which would otherwise lead to infinite MAPE.
    y_true_safe = np.where(y_true == 0, epsilon, y_true)

    mape = np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100
    return mape

print("MAPE calculation function defined.")

"""**Reasoning**:
Now that the `calculate_mape` function is defined, I will calculate the MAPE for the SARIMA, Prophet, and LSTM models using their respective predictions and the actual values from the test set, and then print these values.


"""

sarima_mape = calculate_mape(test_df['Value'], predictions)
prophet_mape = calculate_mape(test_df['Value'], prophet_predictions['yhat'])
lstm_mape = calculate_mape(y_test_rescaled[:, 0], lstm_predictions[:, 0])

print(f"SARIMA Model MAPE: {sarima_mape:.3f}%")
print(f"Prophet Model MAPE: {prophet_mape:.3f}%")
print(f"LSTM Model MAPE: {lstm_mape:.3f}%")

"""## Consolidate and print Performance Metrics

### Subtask:
print a table or print statement showing the RMSE, MAE, and MAPE for all three models (SARIMA, Prophet, and LSTM) to provide a clear quantitative comparison.

**Reasoning**:
I will print the RMSE, MAE, and MAPE for each of the three models (SARIMA, Prophet, and LSTM) to provide a clear quantitative comparison, as requested in the subtask.
"""

print("\n--- Model Performance Comparison ---")
print("-------------------------------------")
print("SARIMA Model:")
print(f"  RMSE: {rmse:.3f}")
print(f"  MAE: {mae:.3f}")
print(f"  MAPE: {sarima_mape:.3f}%")
print("-------------------------------------")
print("Prophet Model:")
print(f"  RMSE: {prophet_rmse:.3f}")
print(f"  MAE: {prophet_mae:.3f}")
print(f"  MAPE: {prophet_mape:.3f}%")
print("-------------------------------------")
print("LSTM Model:")
print(f"  RMSE: {rmse_lstm:.3f}")
print(f"  MAE: {mae_lstm:.3f}")
print(f"  MAPE: {lstm_mape:.3f}%")
print("-------------------------------------")

"""## Consolidated Predictions Visualization

### Subtask:
Create a single plot that visualizes the training data, the actual values from the test set, and the forecasts from all three models (SARIMA, Prophet, and LSTM) on the test set. This will allow for a direct visual comparison of their performance.

**Reasoning**:
I will create a single plot that visualizes the training data, actual values from the test set, and forecasts from all three models (SARIMA, Prophet, and LSTM) on the test set, following the detailed instructions provided.
"""

import matplotlib.pyplot as plt

plt.figure(figsize=(18, 9))

# 1. Plot training data
plt.plot(train_df.index, train_df['Value'], label='Training Data', color='blue', alpha=0.7)

# 2. Plot actual values in the test set
plt.plot(test_df.index, test_df['Value'], label='Actual Values', color='orange', linewidth=2)

# 3. Plot SARIMA forecast
plt.plot(predictions.index, predictions, label='SARIMA Forecast', color='green', linestyle='--', alpha=0.8)

# 4. Plot Prophet forecast
plt.plot(prophet_predictions.index, prophet_predictions['yhat'], label='Prophet Forecast', color='purple', linestyle=':', alpha=0.8)

# 5. Plot LSTM forecast
# Ensure the length of the predictions matches the actual values used for comparison
lstm_prediction_dates = test_df.index[1 : len(lstm_predictions[:, 0]) + 1]
plt.plot(lstm_prediction_dates, lstm_predictions[:, 0], label='LSTM Forecast', color='red', linestyle='-.', alpha=0.8)

# 6. Add title
plt.title('All Models Forecast vs Actuals', fontsize=16)

# 7. Label axes
plt.xlabel('Date', fontsize=12)
plt.ylabel('Value', fontsize=12)

# 8. Include legend
plt.legend(fontsize=10)

# 9. Add grid
plt.grid(True)

# 10. print the plot
plt.show()

"""## Final Comparative Analysis and Summary

### Subtask:
Provide a comprehensive comparative analysis of all three models based on the calculated metrics (RMSE, MAE, MAPE) and the consolidated visualization. Discuss which model performed best overall for this synthetic dataset and explain the potential reasons behind its superior performance, updating the final summary to reflect all models.

## Summary:

### Q&A
Based on the provided metrics and consolidated visualization, the LSTM model performed best overall for this synthetic dataset, closely followed by the Prophet model. The SARIMA model showed significantly higher error rates. The potential reasons for the LSTM and Prophet models' superior performance could be their ability to capture more complex patterns, non-linear relationships, and potentially longer-term dependencies within the data compared to the SARIMA model, which is a linear model. LSTM, as a deep learning model, is particularly adept at learning from sequential data.

### Data Analysis Key Findings
*   **Model Performance Metrics (RMSE, MAE, MAPE):**
    *   **SARIMA Model:** RMSE of 32.742, MAE of 25.388, and MAPE of 4.386%.
    *   **Prophet Model:** RMSE of 17.337, MAE of 14.562, and MAPE of 2.543%.
    *   **LSTM Model:** RMSE of 17.286, MAE of 13.779, and MAPE of 2.447%.
*   **Quantitative Comparison:** The LSTM model demonstrated the lowest error across all metrics (RMSE, MAE, MAPE), indicating the best performance, followed very closely by the Prophet model. The SARIMA model had substantially higher error rates.
*   **Visual Comparison:** The consolidated plot visually confirms that both the Prophet and LSTM models tracked the actual values in the test set much more closely than the SARIMA model, which showed noticeable deviations. The LSTM and Prophet forecasts generally aligned well with the fluctuations and trend of the actual data.

### Insights or Next Steps
*   For this specific synthetic dataset, the Prophet and LSTM models are highly recommended for future forecasting tasks due to their significantly superior performance compared to the SARIMA model.
*   Further investigation could involve hyperparameter tuning for all models, especially the LSTM, and exploring ensemble methods to potentially combine the strengths of Prophet and LSTM for even more robust predictions.
"""