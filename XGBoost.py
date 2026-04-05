# -*- coding: utf-8 -*-

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor   # 新增：XGBoost 回归模型

# ======================
# 1. Load data & set datetime index
# ======================
df = pd.read_csv("2015 - 2024.csv", encoding="gbk")

df["Date"] = pd.to_datetime(df["Date(UTC)"].astype(str), format="%Y%m%d")
df = df.set_index("Date").sort_index()
df = df.asfreq("D")

# target = rainfall
y = df["Rainfall(mm)"].astype(float)

# ======================
# 2. Select features (exclude target + non-numeric identifiers)
# ======================
drop_cols = ["Rainfall(mm)", "Location", "Longitude(°E)", "Latitude(°N)", "Date(UTC)"]
feature_cols = [c for c in df.columns if c not in drop_cols]

X = df[feature_cols].astype(float)

# Remove rows with missing values if any
data = pd.concat([y, X], axis=1).dropna()
y_all = data["Rainfall(mm)"]
X_all = data.drop("Rainfall(mm)", axis=1)

# ======================
# 3. 8:2 time-based split (no shuffle)
# ======================
split_index = int(len(data) * 0.8)

X_train = X_all.iloc[:split_index]
y_train = y_all.iloc[:split_index]
X_test = X_all.iloc[split_index:]
y_test = y_all.iloc[split_index:]

print("Train size:", len(y_train))
print("Test size:", len(y_test))

# ======================
# 4. Feature Standardization (fit on train only)

# ======================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ======================
# 5. Train XGBoost model
# ======================
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    objective="reg:squarederror"
)
model.fit(X_train_scaled, y_train)

# ======================
# 6. Predict
# ======================
pred_val = model.predict(X_test_scaled)
pred_val[pred_val < 0] = 0

# ======================
# 7. Save output
# ======================
out = pd.DataFrame({
    "Date": y_test.index,
    "Actual_Rainfall(mm)": y_test.values,
    "Predicted_Rainfall(mm)": pred_val
})

out["Absolute_Error"] = (out["Actual_Rainfall(mm)"] - out["Predicted_Rainfall(mm)"]).abs()

out.to_csv("XGBoost_prediction.csv", index=False)

print("Saved: XGBoost_prediction.csv")
