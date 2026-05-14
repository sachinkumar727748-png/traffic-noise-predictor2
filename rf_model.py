import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ===============================
# 🔵 LOAD DATA (A-WEIGHTED)
# ===============================
data = pd.read_excel("ANN A.xlsx")

# 🔍 Check columns
print("Columns in dataset:", data.columns)

# ===============================
# 🔧 RENAME COLUMNS (SAFE METHOD)
# ===============================
data.rename(columns={
    "Car/LMV": "Car",
    "Bus/Truck": "Bus",
    "2W ": "2W",
    "3W ": "3W"
}, inplace=True)

# ===============================
# 🎯 SELECT INPUT & OUTPUT
# ===============================
X = data[["2W", "3W", "Car", "Bus", "Tractor"]]
y = data["Leq(A)"]

# ===============================
# ✂️ TRAIN TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ===============================
# 🌳 RANDOM FOREST MODEL
# ===============================
model = RandomForestRegressor(
    n_estimators=150,
    max_depth=10,
    random_state=42
)

# ===============================
# 🧠 TRAIN
# ===============================
model.fit(X_train, y_train)

# ===============================
# 🔮 PREDICT
# ===============================
y_pred = model.predict(X_test)

# ===============================
# 📊 EVALUATION
# ===============================
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("\n🔵 RANDOM FOREST (A-WEIGHTED)")
print("R2:", round(r2, 4))
print("RMSE:", round(rmse, 4))
print("MAE:", round(mae, 4))

# ===============================
# 🧪 NEW INPUT TEST
# ===============================
new_input = pd.DataFrame([[100, 40, 10, 2, 1]],
                         columns=["2W", "3W", "Car", "Bus", "Tractor"])

pred = model.predict(new_input)

print("\nNew Input Prediction (Leq A):", pred[0])

# ===============================
# 🔵 LOAD DATA (C-WEIGHTED)
# ===============================
data_c = pd.read_csv("ANN C.csv")

print("\nColumns in C dataset:", data_c.columns)

# Rename same
data_c.rename(columns={
    "Car/LMV": "Car",
    "Bus/Truck": "Bus",
    "2W ": "2W",
    "3W ": "3W"
}, inplace=True)

# Inputs & output
Xc = data_c[["2W", "3W", "Car", "Bus", "Tractor"]]
yc = data_c["Leq(C)"]

# Split
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    Xc, yc, test_size=0.3, random_state=42
)

# Model
model_c = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42)

# Train
model_c.fit(Xc_train, yc_train)

# Predict
yc_pred = model_c.predict(Xc_test)

# Evaluation
r2_c = r2_score(yc_test, yc_pred)
rmse_c = np.sqrt(mean_squared_error(yc_test, yc_pred))
mae_c = mean_absolute_error(yc_test, yc_pred)

print("\n🟣 RANDOM FOREST (C-WEIGHTED)")
print("R2:", round(r2_c, 4))
print("RMSE:", round(rmse_c, 4))
print("MAE:", round(mae_c, 4))