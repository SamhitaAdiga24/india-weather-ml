import streamlit as st
import pandas as pd
import joblib


# =======================================
# PAGE CONFIGURATION
# =======================================

st.set_page_config(
    page_title="India Weather ML",
    page_icon="🌤️",
    layout="centered"
)


# =======================================
# LOAD MODEL
# =======================================

model = joblib.load("weather_model.pkl")


# =======================================
# CITY INFORMATION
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
# TITLE
# =======================================

st.title("🇮🇳 India Weather ML")

st.write(
    "Predict tomorrow's temperature using "
    "Machine Learning."
)


# =======================================
# CITY
# =======================================

city = st.selectbox(
    "Select City",
    list(cities.keys())
)


# =======================================
# WEATHER INPUTS
# =======================================

st.subheader("Today's Weather")

temperature = st.number_input(
    "Today's Temperature (°C)",
    min_value=-10.0,
    max_value=50.0,
    value=25.0
)

previous_temperature = st.number_input(
    "Previous Day Temperature (°C)",
    min_value=-10.0,
    max_value=50.0,
    value=24.0
)

humidity = st.number_input(
    "Humidity (%)",
    min_value=0.0,
    max_value=100.0,
    value=70.0
)

rainfall = st.number_input(
    "Rainfall (mm)",
    min_value=0.0,
    max_value=500.0,
    value=2.0
)

wind_speed = st.number_input(
    "Wind Speed (km/h)",
    min_value=0.0,
    max_value=100.0,
    value=12.0
)

month = st.slider(
    "Month",
    min_value=1,
    max_value=12,
    value=8
)


# =======================================
# PREDICTION BUTTON
# =======================================

if st.button("🌡️ Predict Tomorrow's Temperature"):

    city_info = cities[city]

    input_data = pd.DataFrame([{

        "previous_temperature":
            previous_temperature,

        "temperature_c":
            temperature,

        "humidity_pct":
            humidity,

        "rainfall_mm":
            rainfall,

        "wind_speed_kmh":
            wind_speed,

        "latitude":
            city_info["latitude"],

        "longitude":
            city_info["longitude"],

        "month":
            month,

        "city_code":
            city_info["city_code"]

    }])

    prediction = model.predict(input_data)[0]

    st.success(
        f"🌤️ Predicted temperature tomorrow: "
        f"**{prediction:.2f} °C**"
    )


# =======================================
# PROJECT INFORMATION
# =======================================

st.divider()

st.subheader("About the Project")

st.write(
    """
    This project uses a Random Forest Regression model
    to predict the next day's temperature using historical
    weather data from Indian cities.

    Features include temperature, humidity, rainfall,
    wind speed, geographical location and month.
    """
)