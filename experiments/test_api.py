import requests

url = "https://api.open-meteo.com/v1/forecast"
params = {
    "latitude": 29.3956,
    "longitude": 71.6836,
    "hourly": "temperature_2m,shortwave_radiation",
    "forecast_days": 1,
    "timezone": "auto",
}

response = requests.get(url, params=params, timeout=15)
data = response.json()

times = data["hourly"]["time"]
temps = data["hourly"]["temperature_2m"]
solar = data["hourly"]["shortwave_radiation"]

print("Live API Data Successful!")
for i in range(5):
    print(f"{times[i]} | Temp: {temps[i]} C | Solar: {solar[i]} W/m2")