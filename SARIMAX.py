# -*- coding: utf-8 -*-
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# ======================
# 1. Load dataset and define temporal index
# ======================
df = pd.read_csv("2015 - 2024.csv", encoding="gbk")

# Convert the date column into datetime format and set it as the index
df["Date"] = pd.to_datetime(df["Date(UTC)"].astype(str), format="%Y%m%d")
df = df.set_index("Date").sort_index()

# Ensure a continuous daily time series frequency
df = df.asfreq("D")

# ======================
# 2. Define target variable (y) and explanatory variables (X)
# ======================
# The target variable represents daily rainfall
y = df["Rainfall(mm)"].astype(float)

# Exclude the target variable and non-informative or non-predictive attributes
drop_cols = ["Rainfall(mm)", "Location", "Longitude(°E)", "Latitude(°N)", "Date(UTC)"]
feature_cols = [c for c in df.columns if c not in drop_cols]

# Construct the feature matrix
X = df[feature_cols].astype(float)

# Concatenate target and features, and remove missing values to ensure alignment
data = pd.concat([y, X], axis=1).dropna()
y_all = data["Rainfall(mm)"]
X_all = data.drop("Rainfall(mm)", axis=1)

print("Total samples after dropna:", len(y_all))
print("Feature columns used:", list(X_all.columns))

# ======================
# 3. Split the dataset into training and testing subsets (80:20 ratio, chronological order preserved)
# ======================
split_index = int(len(y_all) * 0.8)

y_train = y_all.iloc[:split_index]
y_test  = y_all.iloc[split_index:]

X_train = X_all.iloc[:split_index]
X_test  = X_all.iloc[split_index:]

print("Train size:", len(y_train))
print("Test size:", len(y_test))

# ======================
# 4. Construct the SARIMAX model with exogenous variables
# ======================
model = SARIMAX(
    y_train,
    exog=X_train,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False,
)

# Fit the model using maximum likelihood estimation
results = model.fit(disp=False)
print(results.summary())

# ======================
# 5. Generate predictions for the testing period
# ======================
# Note: Exogenous variables corresponding to the prediction horizon must be provided
pred = results.get_prediction(
    start=y_test.index[0],
    end=y_test.index[-1],
    exog=X_test,
    dynamic=False
)

# Extract predicted mean values
pred_val = pred.predicted_mean

# Enforce non-negativity constraint for rainfall predictions
pred_val[pred_val < 0] = 0

# ======================
# 6. Evaluate model performance and save results
# ======================
mae = mean_absolute_error(y_test, pred_val)
rmse = root_mean_squared_error(y_test, pred_val)

print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

# Create a result DataFrame for comparison
out = pd.DataFrame({
    "Date": y_test.index,
    "Actual_Rainfall(mm)": y_test.values,
    "Predicted_Rainfall(mm)": pred_val.values
})

# Compute absolute prediction error
out["Absolute_Error"] = (out["Actual_Rainfall(mm)"] - out["Predicted_Rainfall(mm)"]).abs()

# Save results to CSV file
out.to_csv("SARIMAX_prediction.csv", index=False)
print("Saved: SARIMAX_prediction.csv")