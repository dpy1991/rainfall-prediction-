# -*- coding: utf-8 -*-

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Bidirectional, LSTM, Dense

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
# 5. Reshape for sequence model
# ======================
import numpy as np

# (samples, timesteps=1, features)
X_train_lstm = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

# ======================
# 6. Build & Train CNN-BiLSTM model
# ======================
model = Sequential()


model.add(
    Conv1D(
        filters=64,
        kernel_size=1,
        activation="relu",
        input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])
    )
)

# 双向 LSTM
model.add(Bidirectional(LSTM(64)))

# 输出层
model.add(Dense(1))

model.compile(loss="mse", optimizer="adam")

history = model.fit(
    X_train_lstm,
    y_train.values,
    epochs=150,
    batch_size=32,
    validation_split=0.1,
    verbose=1,
    shuffle=False
)

# ======================
# 7. Predict
# ======================
pred_val = model.predict(X_test_lstm).flatten()
pred_val[pred_val < 0] = 0

# ======================
# 8. Save output
# ======================
out = pd.DataFrame({
    "Date": y_test.index,
    "Actual_Rainfall(mm)": y_test.values,
    "Predicted_Rainfall(mm)": pred_val
})

out["Absolute_Error"] = (out["Actual_Rainfall(mm)"] - out["Predicted_Rainfall(mm)"]).abs()

out.to_csv("CNN-BiLSTM_prediction.csv", index=False)

print("Saved: CNN-BiLSTM_prediction.csv")
