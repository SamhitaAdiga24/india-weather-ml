import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =======================================
# 1. LOAD DATASET
# =======================================

df = pd.read_csv("data/india_weather.csv")

df["date"] = pd.to_datetime(
    df["date"],
    dayfirst=True
)


# =======================================
# 2. SORT DATA
# =======================================

df = df.sort_values(["city", "date"])


# =======================================
# 3. CREATE TARGET
# =======================================

df["tomorrow_temperature"] = (
    df.groupby("city")["temperature_c"]
    .shift(-1)
)


# =======================================
# 4. CREATE PREVIOUS DAY TEMPERATURE
# =======================================

df["previous_temperature"] = (
    df.groupby("city")["temperature_c"]
    .shift(1)
)


# =======================================
# 5. REMOVE MISSING VALUES
# =======================================

df = df.dropna(
    subset=[
        "tomorrow_temperature",
        "previous_temperature"
    ]
)


# =======================================
# 6. CREATE DATE FEATURES
# =======================================

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day


# =======================================
# 7. ENCODE CITY
# =======================================

df["city_code"] = (
    df["city"].astype("category").cat.codes
)


# =======================================
# 8. SELECT FEATURES
# =======================================

features = [
    "previous_temperature",
    "temperature_c",
    "humidity_pct",
    "rainfall_mm",
    "wind_speed_kmh",
    "latitude",
    "longitude",
    "month",
    "city_code"
]

X = df[features]

y = df["tomorrow_temperature"]


# =======================================
# 9. TIME-BASED TRAIN / TEST SPLIT
# =======================================

train = df[df["year"] < 2025]

test = df[df["year"] == 2025]


X_train = train[features]
y_train = train["tomorrow_temperature"]

X_test = test[features]
y_test = test["tomorrow_temperature"]


print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# =======================================
# 10. CREATE MODEL
# =======================================

model = RandomForestRegressor(
    n_estimators=150,
    random_state=42,
    n_jobs=-1
)


# =======================================
# 11. TRAIN MODEL
# =======================================

print("\nTraining model...")

model.fit(X_train, y_train)
# Save trained model
joblib.dump(model, "weather_model.pkl")

print("Model saved as weather_model.pkl")
print("Model training completed!")


# =======================================
# 12. PREDICTION
# =======================================

y_pred = model.predict(X_test)


# =======================================
# 13. EVALUATION
# =======================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

mse = mean_squared_error(
    y_test,
    y_pred
)

rmse = mse ** 0.5

r2 = r2_score(
    y_test,
    y_pred
)


print("\n========== MODEL RESULTS ==========")

print("MAE :", round(mae, 2), "°C")
print("RMSE:", round(rmse, 2), "°C")
print("R²  :", round(r2, 2))


# =======================================
# 14. ACTUAL VS PREDICTED
# =======================================

results = pd.DataFrame({
    "Date": test["date"].values,
    "City": test["city"].values,
    "Actual Temperature": y_test.values,
    "Predicted Temperature": y_pred
})

print("\nActual vs Predicted:")
print(results.head(10))