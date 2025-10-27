"""#dane z tomorrow.io

from django.core.management.base import BaseCommand
from django.utils.timezone import make_aware
from datetime import datetime, timedelta
import requests
from myapp.models import WeatherObservation

class Command(BaseCommand):

    def handle(self, *args, **kwargs):
        # === KONFIGURACJA ===
        API_KEY = "hGwfzr46OlWlgtPzJCcOQcjJyLCPXF4e"
        LAT, LON = 52.2297, 21.0122  # Warszawa
        CITY = "Warsaw"
        BASE_URL = "https://api.tomorrow.io/v4/timelines"

        now = datetime.utcnow()
        start = (now - timedelta(days=1)).replace(minute=0, second=0, microsecond=0).isoformat() + "Z"
        end = (now + timedelta(days=3)).replace(minute=0, second=0, microsecond=0).isoformat() + "Z"

        params = {
            "location": f"{LAT},{LON}",
            "fields": [
                "temperature",
                "humidity",
                "pressureSurfaceLevel",
                "windSpeed",
                "precipitationProbability",
                "cloudCover",
                "uvIndex",
                "weatherCode"
            ],
            "timesteps": "1h",
            "units": "metric",
            "startTime": start,
            "endTime": end,
            "apikey": API_KEY
        }

        response = requests.get(BASE_URL, params=params)
        if response.status_code != 200:
            self.stderr.write(f"Błąd zapytania: {response.status_code} {response.text}")
            return

        data = response.json()

        self.stdout.write("Dane pobrane. Zapisuję do bazy...")

        for timeline in data["data"]["timelines"]:
            is_forecast = timeline["timestep"] == "1h"

            for entry in timeline["intervals"]:
                dt = make_aware(datetime.fromisoformat(entry["startTime"].replace("Z", "")))
                values = entry["values"]

                # Jeśli dane są z przeszłości – to traktujemy je jako rzeczywiste (pomiar)
                is_actual = dt < make_aware(datetime.utcnow())

                record, created = WeatherObservation.objects.get_or_create(
                    date=dt,
                    latitude=LAT,
                    longitude=LON,
                    is_forecast=not is_actual,
                    defaults={
                        "city": CITY,
                        "temperature": values.get("temperature"),
                        "pressure": values.get("pressureSurfaceLevel"),
                        "humidity": values.get("humidity"),
                        "wind_speed": values.get("windSpeed"),
                        "precipitation_probability": values.get("precipitationProbability"),
                        "cloud_cover": values.get("cloudCover"),
                        "uv_index": values.get("uvIndex"),
                        "weather_code": values.get("weatherCode"),
                    }
                )

                if not created:
                # aktualizuj dane pogodowe, NIE zmieniaj headache
                    record.city = CITY
                    record.temperature = values.get("temperature")
                    record.pressure = values.get("pressureSurfaceLevel")
                    record.humidity = values.get("humidity")
                    record.wind_speed = values.get("windSpeed")
                    record.precipitation_probability = values.get("precipitationProbability")
                    record.cloud_cover = values.get("cloudCover")
                    record.uv_index = values.get("uvIndex")
                    record.weather_code = values.get("weatherCode")
                    record.save()

        self.stdout.write("Zakończono zapis danych pogodowych.")

class Command(BaseCommand):
    help = 'Aktualizuje dane pogodowe z Tomorrow.io (pomiar + prognoza)'

    API_KEY = 'hGwfzr46OlWlgtPzJCcOQcjJyLCPXF4e'
    LATITUDE = 52.2297  # przykład: Warszawa
    LONGITUDE = 21.0122
    CITY_NAME = 'Warszawa'

    def fetch_weather_data(self):
        url = 'https://api.tomorrow.io/v4/weather/forecast'
        params = {
            'location': f'{self.LATITUDE},{self.LONGITUDE}',
            'apikey': self.API_KEY,
            'fields': ','.join([
                'temperature', 'pressureSurfaceLevel', 'humidity',
                'windSpeed', 'precipitationProbability', 'cloudCover',
                'uvIndex', 'weatherCode'
            ]),
            'units': 'metric',
            'timesteps': ['1h', '1d'],
            'startTime': datetime.utcnow().isoformat() + 'Z',
            'endTime': (datetime.utcnow() + timedelta(days=5)).isoformat() + 'Z'
        }

        response = requests.get(url, params=params)
        response.raise_for_status()
        return response.json()

    def handle(self, *args, **options):
        self.stdout.write("⏳ Pobieranie danych pogodowych z Tomorrow.io...")

        try:
            data = self.fetch_weather_data()
        except Exception as e:
            self.stderr.write(f"Błąd pobierania danych: {e}")
            return

        now = make_aware(datetime.utcnow())

        # 1. Zmieniamy stare prognozy na pomiary
        expired_forecasts = WeatherObservation.objects.filter(
            is_forecast=True,
            date__lte=now,
            latitude=self.LATITUDE,
            longitude=self.LONGITUDE
        )

        updated_count = 0
        for forecast in expired_forecasts:
    # Spróbuj usunąć istniejący pomiar (is_forecast=False) dla tej samej daty i lokalizacji
            WeatherObservation.objects.filter(
                date=forecast.date,
                latitude=forecast.latitude,
                longitude=forecast.longitude,
                is_forecast=False
        ).delete()

    # Zmień prognozę na pomiar
        forecast.is_forecast = False
        forecast.save()
        updated_count += 1

        self.stdout.write(f"✅ Zmieniono {updated_count} prognoz na pomiary.")

        # 2. Dodajemy / aktualizujemy prognozy
        timelines = data.get('timelines', {})

        total_created = 0
        total_updated = 0

        for key, timeline in timelines.items():  # key = '1h', '1d', etc.
            observations = timeline.get('intervals', [])

            for entry in observations:
                dt = make_aware(datetime.fromisoformat(entry['startTime'].replace('Z', '+00:00')))
                values = entry['values']

                obj, created = WeatherObservation.objects.update_or_create(
                    date=dt,
                    latitude=self.LATITUDE,
                    longitude=self.LONGITUDE,
                    is_forecast=True,
                    defaults={
                        'temperature': values.get('temperature'),
                        'pressure': values.get('pressureSurfaceLevel'),
                        'humidity': values.get('humidity'),
                        'wind_speed': values.get('windSpeed'),
                        'precipitation_probability': values.get('precipitationProbability'),
                        'cloud_cover': values.get('cloudCover'),
                        'uv_index': values.get('uvIndex'),
                        'weather_code': values.get('weatherCode'),
                        'city': self.CITY_NAME,
                    }
                )
                if created:
                    total_created += 1
                else:
                    total_updated += 1

        self.stdout.write(f"✅ Dodano {total_created} prognoz, zaktualizowano {total_updated}.")
        self.stdout.write("🎉 Aktualizacja zakończona.")"""

from django.core.management.base import BaseCommand
from django.db import transaction
from django.utils import timezone
from datetime import datetime, timedelta
import os
import requests
from django.utils import timezone
from datetime import datetime

from myapp.models import WeatherObservation


class Command(BaseCommand):
    """
    Aktualizuje bazę WeatherObservation:
    - pobiera 'realtime' (pomiar) oraz 'forecast' 1-h (prognoza)
    - stare prognozy zamienia w pomiary
    - pomiary ↔ prognozy identyfikujemy po (date, lat, lon, is_forecast)
    """
    help = "Pobiera bieżącą pogodę + godzinową prognozę i aktualizuje bazę"

    # Domyślne współrzędne (Warszawa) można podać też przez --lat / --lon
    DEFAULT_LAT = 52.2297
    DEFAULT_LON = 21.0122
    DEFAULT_CITY = "Warszawa"

    # Pobierz klucz z ENV; jeśli brak – wartość testowa (ograniczone limity)
    API_KEY = "hGwfzr46OlWlgtPzJCcOQcjJyLCPXF4e"

    # Pola, które nas interesują – zarówno w realtime jak i forecast
    FIELDS = [
        "temperature",
        "pressureSurfaceLevel",
        "humidity",
        "windSpeed",
        "precipitationProbability",
        "cloudCover",
        "uvIndex",
        "weatherCode",
    ]

    def _parse_iso_to_utc(self, iso_str: str):
        """
        Zamienia ISO-8601 na datetime świadomy UTC.
        Przyjmuje zarówno 'Z' jak i brak strefy.
        """
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = timezone.make_aware(dt, timezone.utc)
        return dt.astimezone(timezone.utc)

    def add_arguments(self, parser):
        parser.add_argument("--lat", type=float, help="Szerokość geo")
        parser.add_argument("--lon", type=float, help="Długość geo")
        parser.add_argument("--city", type=str, help="Nazwa miasta")
        parser.add_argument(
            "--hours-back",
            type=int,
            default=24,
            help="Ile godzin wstecz pobierać danych (domyślnie 24)",
        )
        parser.add_argument(
            "--days-forward",
            type=int,
            default=5,
            help="Ile dni do przodu pobierać prognozę (domyślnie 5)",
        )

    # ---------- API helpers -------------------------------------------------

    def _api_get(self, endpoint: str, **params) -> dict:
        base = f"https://api.tomorrow.io/v4/weather/{endpoint}"
        final = {
            "location": f"{self.lat},{self.lon}",
            "apikey": self.API_KEY,
            "units": "metric",
            **params,
        }
        resp = requests.get(base, params=final, timeout=15)
        resp.raise_for_status()
        return resp.json()

    def fetch_realtime(self) -> dict:
        """Zwraca dict: {'data': {'values': {...}}, 'time': iso}"""
        return self._api_get(
            "realtime",
            fields=",".join(self.FIELDS),
        )

    def fetch_forecast(self, start_iso: str, end_iso: str) -> dict:
        """Zwraca strukturę z timelines['1h']['intervals']"""
        return self._api_get(
            "forecast",
            timesteps="1h",
            fields=",".join(self.FIELDS),
            startTime=start_iso,
            endTime=end_iso,
        )

    # ---------- główna logika ----------------------------------------------

    @transaction.atomic
    def handle(self, *args, **opts):
        self.lat = opts.get("lat") or self.DEFAULT_LAT
        self.lon = opts.get("lon") or self.DEFAULT_LON
        self.city = opts.get("city") or self.DEFAULT_CITY

        now_utc = timezone.now()

        # 1️⃣  Pobierz pomiar i prognozę
        self.stdout.write("⏳ Pobieram realtime...")
        realtime = self.fetch_realtime()

        self.stdout.write("⏳ Pobieram forecast...")
        start_iso = (now_utc - timedelta(hours=opts["hours_back"])).isoformat().replace("+00:00", "Z")
        end_iso = (now_utc + timedelta(days=opts["days_forward"])).isoformat().replace("+00:00", "Z")
        forecast = self.fetch_forecast(start_iso, end_iso)

        # 2️⃣  Zamień stare prognozy na pomiary
        outdated = WeatherObservation.objects.filter(
            is_forecast=True,
            date__lte=now_utc,
            latitude=self.lat,
            longitude=self.lon,
        )
        changed = outdated.update(is_forecast=False)
        self.stdout.write(f"✅ Zamieniono {changed} przestarzałych prognoz na pomiary.")

        # 3️⃣  Zapisz / nadpisz bieżący pomiar
        rt_values = realtime["data"]["values"]
        rt_time = self._parse_iso_to_utc(realtime["data"]["time"])
        self._upsert(dt=rt_time, vals=rt_values, is_forecast=False)

        # 4️⃣  Zapisz / nadpisz prognozę 1-h (wraz z historią)
        intervals = (
            forecast.get("timelines", {})
            .get("1h", {})
            .get("intervals", [])
        )

        created, updated = 0, 0
        for item in intervals:
            dt = self._parse_iso_to_utc(item["startTime"])
            is_forecast = dt > now_utc
            new = self._upsert(dt=dt, vals=item["values"], is_forecast=is_forecast)
            created += 1 if new else 0
            updated += 0 if new else 1

        self.stdout.write(f"🎉 Zapisano: {created} nowych, {updated} nadpisanych rekordów.")

    # ---------- narzędzie pomocnicze ---------------------------------------

    def _upsert(self, *, dt, vals: dict, is_forecast: bool) -> bool:
        """
        Zwraca True jeśli utworzył, False gdy zaktualizował istniejący
        (może też 'przekonwertować' forecast→pomiar).
        """
        obj, created = WeatherObservation.objects.get_or_create(
            date=dt,
            latitude=self.lat,
            longitude=self.lon,
            defaults={
                "city": self.city,
                "is_forecast": is_forecast,
            },
        )

        # Jeśli status (forecast/pomiar) się zmienił – zaktualizuj
        if obj.is_forecast != is_forecast:
            obj.is_forecast = is_forecast

        # Uzupełnij / nadpisz pola meteorologiczne
        obj.temperature = vals.get("temperature")
        obj.pressure = vals.get("pressureSurfaceLevel")
        obj.humidity = vals.get("humidity")
        obj.wind_speed = vals.get("windSpeed")
        obj.precipitation_probability = vals.get("precipitationProbability")
        obj.cloud_cover = vals.get("cloudCover")
        obj.uv_index = vals.get("uvIndex")
        obj.weather_code = vals.get("weatherCode")
        obj.city = self.city
        obj.save(update_fields=[
            "is_forecast",
            "temperature",
            "pressure",
            "humidity",
            "wind_speed",
            "precipitation_probability",
            "cloud_cover",
            "uv_index",
            "weather_code",
            "city",
        ])
        return created