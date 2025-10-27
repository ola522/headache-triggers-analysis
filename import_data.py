import os
import django
import pandas as pd

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'headachePrediction.settings')
django.setup()

from myapp.models import WeatherObservation

df = pd.read_excel('data.xlsx')

WeatherObservation.objects.all().delete()
print("🗑️ Poprzednie dane usunięte.")

def none_if_nan(value):
    return None if pd.isna(value) else value

for _, row in df.iterrows():
    WeatherObservation.objects.create(
        city=none_if_nan(row.get('city')),
        latitude=none_if_nan(row.get('latitude')),
        longitude=none_if_nan(row.get('longitude')),
        date=none_if_nan(row.get('date')),
        temperature=none_if_nan(row.get('temperature')),
        humidity=none_if_nan(row.get('humidity')),
        pressure=none_if_nan(row.get('pressure')),
        wind_speed=none_if_nan(row.get('wind_speed')),
        precipitation_probability=none_if_nan(row.get('precipitation_probability')),
        cloud_cover=none_if_nan(row.get('cloud_cover')),
        uv_index=none_if_nan(row.get('uv_index')),
        weather_code=none_if_nan(row.get('weather_code')),  # <- to linia powodująca błąd!
        is_forecast=bool(row.get('is_forecast')),
        headache=bool(row.get('headache'))
    )

print("✅ Import zakończony.")

"""for _, row in df.iterrows():
    Pomiar.objects.create(
        time=row['time'],
        minAirTemp=row['minAirTemp'],
        averageAirTemp=row['averageAirTemp'],
        maxAirTemp=row['maxAirTemp'],
        #minWindchill=row['minWindchill'],
        averageWindchill=row['averageWindchill'],
        maxWindchill=row['maxWindchill'],
        minHeatindex=row['minHeatindex'],
        averageHeatindex=row['averageHeatindex'],
        maxHeatindex=row['maxHeatindex'],
        minRelativeHumidity=row['minRelativeHumidity'],
        averageRelativeHumidity=row['averageRelativeHumidity'],
        maxRelativeHumidity=row['maxRelativeHumidity'],
        minDewpoint=row['minDewPointTemperature'],
        averageDewpoint=row['averageDewPointTemperature'],
        maxDewpoint=row['maxDewPointTemperature'],
        minPressure=row['minAirPressure'],
        averagePressure=row['averageAirPressure'],
        maxPressure=row['maxAirPressure'],
        minSeaLevelPressure=row['minSeaLevelPressure'],
        averageSeaLevelPressure=row['averageSeaLevelPressure'],
        maxSeaLevelPressure=row['maxSeaLevelPressure'],
        minWindDirection=row['minWindDirection'],
        averageWindDirection=row['averageWindDirection'],
        maxWindDirection=row['maxWindDirection'],
        maxWindSpeed=row['maxWindSpeed'],
        averageWindSpeed=row['averageWindSpeed'],
        minWindSpeed=row['minWindSpeed'],
        rainAccumulation=row['rainAccumulation'],
        rainIntensity=row['rainIntensity'],
        minPm10=row['minPm10'],
        averagePm10=row['averagePm10'],
        maxPm10=row['maxPm10'],
        headache=bool(row['headache'])
    )"""

