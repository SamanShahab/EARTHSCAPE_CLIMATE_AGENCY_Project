import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)
n = 500

locations = ['Karachi', 'Lahore', 'Islamabad', 'Quetta', 'Peshawar', 'Multan', 'Faisalabad', 'Hyderabad']
base_temp = {'Karachi': 30, 'Lahore': 28, 'Islamabad': 22, 'Quetta': 18,
             'Peshawar': 27, 'Multan': 32, 'Faisalabad': 29, 'Hyderabad': 31}

rows = []
start_date = datetime(2020, 1, 1)

for i in range(n):
    date = start_date + timedelta(days=i * 3)
    loc = random.choice(locations)
    month = date.month
    if month in [12, 1, 2]:
        season = 'Winter'
    elif month in [3, 4, 5]:
        season = 'Spring'
    elif month in [6, 7, 8]:
        season = 'Summer'
    else:
        season = 'Autumn'

    season_adj = {'Summer': 8, 'Winter': -8, 'Spring': 2, 'Autumn': -2}[season]
    temp = round(base_temp[loc] + season_adj + np.random.normal(0, 3), 1)
    humidity = round(np.random.uniform(35, 90), 1)
    rainfall = round(max(0, np.random.exponential(15)), 1)
    wind = round(np.random.uniform(5, 40), 1)
    pressure = round(np.random.uniform(995, 1020), 1)
    co2 = round(np.random.uniform(410, 445), 1)
    solar = round(np.random.uniform(200, 900), 1)
    uv = round(np.random.uniform(1, 11), 1)
    soil = round(np.random.uniform(20, 70), 1)
    veg = round(np.random.uniform(0.1, 0.8), 2)
    sea = round(np.random.uniform(0, 0.5), 2)

    risk_score = (temp - 20) * 0.4 + humidity * 0.1 + co2 * 0.05 - pressure * 0.02
    risk = 'Low' if risk_score < 15 else ('Medium' if risk_score < 25 else 'High')

    rows.append([
        date.strftime('%Y-%m-%d'), loc, temp, round(temp + 3, 1), round(temp - 3, 1),
        humidity, rainfall, wind, pressure, co2, solar, uv, soil, veg, sea,
        round(np.random.uniform(24, 27), 2), round(np.random.uniform(68, 72), 2),
        date.year, date.month, season, risk
    ])

cols = [
    'Date', 'Location', 'Temperature', 'Max_Temperature', 'Min_Temperature',
    'Humidity', 'Rainfall', 'Wind_Speed', 'Pressure', 'CO2',
    'Solar_Radiation', 'UV_Index', 'Soil_Moisture', 'Vegetation_Index', 'Sea_Level',
    'Latitude', 'Longitude', 'Year', 'Month', 'Season', 'Climate_Risk'
]

df = pd.DataFrame(rows, columns=cols)
df.to_excel('dataset/climate_data.xlsx', index=False)
print(f'Dataset created: {len(df)} rows, {len(df.columns)} columns')
print(df['Climate_Risk'].value_counts().to_string())
