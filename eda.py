import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =======================================
# 1. LOAD DATASET
# =======================================

df = pd.read_csv("data/india_weather.csv")

# Convert date to datetime
df["date"] = pd.to_datetime(df["date"], dayfirst=True)


# =======================================
# 2. BASIC INFORMATION
# =======================================

print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nBasic statistics:")
print(df.describe())


# =======================================
# 3. CREATE TARGET VARIABLE
# =======================================

# Sort by city and date
df = df.sort_values(["city", "date"])

# Get tomorrow's temperature for each city
df["tomorrow_temperature"] = (
    df.groupby("city")["temperature_c"].shift(-1)
)

# Remove the last row of each city
# because there is no tomorrow temperature available
df = df.dropna(subset=["tomorrow_temperature"])


# Display the new dataset
print("\nDataset after creating target:")
print(df[[
    "date",
    "city",
    "temperature_c",
    "humidity_pct",
    "rainfall_mm",
    "wind_speed_kmh",
    "tomorrow_temperature"
]].head(10))


# =======================================
# 4. AVERAGE TEMPERATURE BY CITY
# =======================================

city_temperature = df.groupby("city")["temperature_c"].mean()

print("\nAverage temperature by city:")
print(city_temperature)

plt.figure(figsize=(10, 5))

city_temperature.plot(kind="bar")

plt.title("Average Temperature by Indian City")
plt.xlabel("City")
plt.ylabel("Temperature (°C)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.show()


# =======================================
# 5. TEMPERATURE TREND OVER YEARS
# =======================================

# Extract year from date
df["year"] = df["date"].dt.year

# Calculate average temperature for each year
yearly_temperature = df.groupby("year")["temperature_c"].mean()

print("\nAverage temperature by year:")
print(yearly_temperature)

plt.figure(figsize=(10, 5))

yearly_temperature.plot(
    kind="line",
    marker="o"
)

plt.title("Average Temperature in India Over the Years")
plt.xlabel("Year")
plt.ylabel("Average Temperature (°C)")
plt.grid(True)
plt.tight_layout()

plt.show()