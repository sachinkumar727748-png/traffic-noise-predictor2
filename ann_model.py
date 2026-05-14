import pandas as pd

# Load dataset
df_A = pd.read_csv("ANN_A_dataset.csv")

print("Dataset loaded successfully")

# Separate inputs (X) and output (y)
X = df_A.drop(columns=["Leq(A)"])
y = df_A["Leq(A)"]

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

from sklearn.model_selection import train_test_split

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("\nTraining data size:", len(X_train))
print("Testing data size:", len(X_test))

from sklearn.preprocessing import StandardScaler

# Create scaler
scaler = StandardScaler()

# Fit scaler on training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform test data
X_test_scaled = scaler.transform(X_test)

print("\nData scaling complete")

from sklearn.neural_network import MLPRegressor

# Create ANN model
model = MLPRegressor(
    hidden_layer_sizes=(20, 15),  # 2 hidden layers
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42
)

# Train model
model.fit(X_train_scaled, y_train)

print("\nModel training complete")

# Make predictions
y_pred = model.predict(X_test_scaled)

print("\nPrediction complete")

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np

# Calculate evaluation metrics
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("\nModel Evaluation Results:")
print("R² Score:", round(r2, 4))
print("RMSE:", round(rmse, 4))
print("MAE:", round(mae, 4))

# -------- NEW TRAFFIC PREDICTION --------

# Example new traffic input
new_traffic = [[100, 40, 10, 2, 1]]  
# Format: [[2W, 3W, Car/LMV, Bus/Truck, Tractor]]

# Scale the new input using SAME scaler
new_traffic_scaled = scaler.transform(new_traffic)

# Predict Leq
predicted_leq = model.predict(new_traffic_scaled)

print("\nNew Traffic Input:", new_traffic[0])
print("Predicted Leq(A):", round(predicted_leq[0], 2))





# ==============================
# C-WEIGHTED MODEL
# ==============================

print("\n\n----- C-WEIGHTED MODEL -----")

# Load C dataset
df_C = pd.read_csv("ANN_C_dataset.csv")

# Separate inputs and output
X_C = df_C.drop(columns=["Leq(C)"])
y_C = df_C["Leq(C)"]

from sklearn.model_selection import train_test_split

X_C_train, X_C_test, y_C_train, y_C_test = train_test_split(
    X_C, y_C, test_size=0.3, random_state=42
)


from sklearn.preprocessing import StandardScaler

scaler_C = StandardScaler()

X_C_train_scaled = scaler_C.fit_transform(X_C_train)
X_C_test_scaled = scaler_C.transform(X_C_test)


from sklearn.neural_network import MLPRegressor

model_C = MLPRegressor(
    hidden_layer_sizes=(20, 15),
    activation='relu',
    solver='adam',
    max_iter=2000,
    random_state=42
)

model_C.fit(X_C_train_scaled, y_C_train)

print("C-weight model training complete")


# Predict
y_C_pred = model_C.predict(X_C_test_scaled)

# Evaluate
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np

r2_C = r2_score(y_C_test, y_C_pred)
rmse_C = np.sqrt(mean_squared_error(y_C_test, y_C_pred))
mae_C = mean_absolute_error(y_C_test, y_C_pred)

print("\nC-Model Evaluation Results:")
print("R² Score:", round(r2_C, 4))
print("RMSE:", round(rmse_C, 4))
print("MAE:", round(mae_C, 4))


import joblib

joblib.dump(model, "model_A.pkl")
joblib.dump(scaler, "scaler_A.pkl")

joblib.dump(model_C, "model_C.pkl")
joblib.dump(scaler_C, "scaler_C.pkl")

print("Models saved successfully")
