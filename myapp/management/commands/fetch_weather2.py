from django.core.management.base import BaseCommand
from django.utils import timezone
from datetime import timedelta
import requests

from django.contrib.auth import get_user_model
from decimal import Decimal
from myapp.models import WeatherObservation, LastKnownLocation, normalize_coord

API_KEY  = "hGwfzr46OlWlgtPzJCcOQcjJyLCPXF4e"
BASE_URL = "https://api.tomorrow.io/v4/timelines"

User = get_user_model()

default_user = User.objects.get(id=1)

class Command(BaseCommand):
    help = "Pobiera prognozy z Tomorrow.io dla każdego użytkownika"

    def handle(self, *args, **kwargs):
        now    = timezone.now()
        start  = (now - timedelta(days=1)).replace(minute=0, second=0, microsecond=0).isoformat().replace("+00:00", "Z")
        end    = (now + timedelta(days=3)).replace(minute=0, second=0, microsecond=0).isoformat().replace("+00:00", "Z")

        # 1) iterujemy po użytkownikach, którzy mają zapisaną lokalizację
        for loc in LastKnownLocation.objects.select_related("user"):
            if loc.user.id == 1:
                continue
            lat_f, lon_f = float(loc.latitude), float(loc.longitude)   # Decimal → float
            params = {
                "location": f"{lat_f},{lon_f}",
                "fields": [
                    "temperature", "humidity", "pressureSurfaceLevel",
                    "windSpeed", "precipitationProbability", "cloudCover",
                    "uvIndex", "weatherCode"
                ],
                "timesteps": "1h",
                "units": "metric",
                "startTime": start,
                "endTime": end,
                "apikey": API_KEY,
            }

            resp = requests.get(BASE_URL, params=params)
            if resp.status_code != 200:
                self.stderr.write(
                    f"[{loc.user}] Błąd {resp.status_code}: {resp.text[:120]}"
                )
                continue

            data = resp.json()
            self.stdout.write(f"• {loc.user}  ({loc.city or lat_f,lon_f})")

            for timeline in data["data"]["timelines"]:
                for entry in timeline["intervals"]:
                    dt     = timezone.datetime.fromisoformat(entry["startTime"].replace("Z", "+00:00"))
                    values = entry["values"]
                    is_fc  = dt >= now

                    record, created = WeatherObservation.objects.get_or_create(
                        user      = loc.user,
                        date      = dt,
                        latitude  = normalize_coord(lat_f),
                        longitude = normalize_coord(lon_f),
                        defaults  = {
                            "city":       loc.city,
                            "temperature": values.get("temperature"),
                            "pressure":    values.get("pressureSurfaceLevel"),
                            "humidity":    values.get("humidity"),
                            "wind_speed":  values.get("windSpeed"),
                            "precipitation_probability": values.get("precipitationProbability"),
                            "cloud_cover": values.get("cloudCover"),
                            "uv_index":    values.get("uvIndex"),
                            "weather_code":values.get("weatherCode"),
                            "is_forecast": is_fc,
                        },
                    )

                    # aktualizacja bez nadpisywania headache
                    record.is_forecast              = is_fc
                    record.city                     = loc.city
                    record.temperature              = values.get("temperature")
                    record.pressure                 = values.get("pressureSurfaceLevel")
                    record.humidity                 = values.get("humidity")
                    record.wind_speed               = values.get("windSpeed")
                    record.precipitation_probability= values.get("precipitationProbability")
                    record.cloud_cover              = values.get("cloudCover")
                    record.uv_index                 = values.get("uvIndex")
                    record.weather_code             = values.get("weatherCode")
                    record.save(update_fields=[
                        "is_forecast","city","temperature","pressure","humidity",
                        "wind_speed","precipitation_probability","cloud_cover",
                        "uv_index","weather_code"
                    ])

        self.stdout.write("✓ Zakończono zapisywanie danych pogodowych")