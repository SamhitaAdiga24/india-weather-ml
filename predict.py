import pandas as pd
import joblib


# =======================================
# 1. LOAD TRAINED MODEL
# =======================================

model = joblib.load("weather_model.pkl")

print("Weather prediction model loaded!")


# =======================================
# 2. CITY INFORMATION
# =======================================

cities = {
    "Bengaluru": {
        "latitude": 12.97,
        "longitude": 77.59,
        "city_code": 0
    },

    "Chennai": {
        "latitude": 13.08,
        "longitude": 80.27,
        "city_code": 1
    },

    "Delhi": {
        "latitude": 28.61,
        "longitude": 77.21,
        "city_code": 2
    },

    "Hyderabad": {
        "latitude": 17.39,
        "longitude": 78.49,
        "city_code": 3
    },

    "Jaipur": {
        "latitude": 26.91,
        "longitude": 75.79,
        "city_code": 4
    },

    "Kolkata": {
        "latitude": 22.57,
        "longitude": 88.36,
        "city_code": 5
    },

    "Mumbai": {
        "latitude": 19.08,
        "longitude": 72.88,
        "city_code": 6
    },

    "Pune": {
        "latitude": 18.52,
        "longitude": 73.86,
        "city_code": 7
    }
}


# =======================================
# 3. GET USER INPUT
# =======================================

print("\nAvailable cities:")

for city in cities:
    print("-", city)


city = input("\nEnter city: ")

if city not in cities:
    print("Invalid city!")
    exit()


temperature = float(
    input("Enter today's temperature (°C): ")
)

humidity = float(
    input("Enter today's humidity (%): ")
)

rainfall = float(
    input("Enter today's rainfall (mm): ")
)

wind_speed = float(
    input("Enter today's wind speed (km/h): ")
)

previous_temperature = float(
    input("Enter previous day's temperature (°C): ")
)

month = int(
    input("Enter month (1-12): ")
)


# =======================================
# 4. GET CITY INFORMATION
# =======================================

city_info = cities[city]


# =======================================
# 5. CREATE INPUT DATA
# =======================================

input_data = pd.DataFrame([{

    "previous_temperature": previous_temperature,

    "temperature_c": temperature,

    "humidity_pct": humidity,

    "rainfall_mm": rainfall,

    "wind_speed_kmh": wind_speed,

    "latitude": city_info["latitude"],

    "longitude": city_info["longitude"],

    "month": month,

    "city_code": city_info["city_code"]

}])


# =======================================
# 6. MAKE PREDICTION
# =======================================

prediction = model.predict(input_data)[0]


# =======================================
# 7. DISPLAY RESULT
# =======================================

print("\n================================")

print("🌤️ WEATHER PREDICTION")

print("================================")

print("City:", city)

print(
    "Predicted temperature tomorrow:",
    round(prediction, 2),
    "°C"
)

print("================================")