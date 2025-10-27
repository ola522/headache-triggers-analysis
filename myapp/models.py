from django.db import models
from decimal import Decimal, ROUND_HALF_UP
from django.conf import settings
from django.utils import timezone
from django.db.models import Q, UniqueConstraint

# Create your models here.

class Pomiar(models.Model):
    time = models.DateTimeField()
    minAirTemp = models.FloatField()
    averageAirTemp = models.FloatField()
    maxAirTemp = models.FloatField()
    #minWindchill = models.FloatField()
    averageWindchill = models.FloatField()
    maxWindchill = models.FloatField()
    minHeatindex = models.FloatField()
    averageHeatindex = models.FloatField()
    maxHeatindex = models.FloatField()
    minRelativeHumidity = models.FloatField()
    averageRelativeHumidity = models.FloatField()
    maxRelativeHumidity = models.FloatField()
    minDewpoint = models.FloatField()
    averageDewpoint = models.FloatField()
    maxDewpoint = models.FloatField()
    minPressure = models.FloatField()
    averagePressure = models.FloatField()
    maxPressure = models.FloatField()
    minSeaLevelPressure = models.FloatField()
    averageSeaLevelPressure = models.FloatField()
    maxSeaLevelPressure = models.FloatField()
    minWindDirection = models.FloatField()
    averageWindDirection = models.FloatField()
    maxWindDirection = models.FloatField()
    maxWindSpeed = models.FloatField()
    averageWindSpeed = models.FloatField()
    minWindSpeed = models.FloatField()
    rainAccumulation = models.FloatField()
    rainIntensity = models.FloatField()
    minPm10 = models.FloatField()
    averagePm10 = models.FloatField()
    maxPm10 = models.FloatField()
    headache = models.BooleanField()

class WeatherForecast(models.Model):
    city = models.CharField(max_length=100)
    date = models.DateTimeField()
    temperature = models.FloatField()
    pressure = models.FloatField()
    humidity = models.FloatField()
    wind_speed = models.FloatField()
    description = models.CharField(max_length=100)
    is_forecast = models.BooleanField(default=True)  # True = prognoza, False = pomiar

    class Meta:
        unique_together = ('city', 'date', 'is_forecast')
        ordering = ['-date']


#######################

def normalize_coord(value: float, places: int = 4) -> Decimal:
    """
    Zaokrągla float -> Decimal do 'places' miejsc po przecinku.
    4 miejsca ~ 11 m precyzji.
    """
    quant = Decimal(10) ** -places         # 0.0001
    return Decimal(value).quantize(quant, ROUND_HALF_UP)


class LastKnownLocation(models.Model):
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="last_location",
    )
    latitude  = models.DecimalField(max_digits=8, decimal_places=4, default=52.2297)
    longitude = models.DecimalField(max_digits=9, decimal_places=4, default=21.0122)
    city      = models.CharField(max_length=128, blank=True, default="Warszawa")
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=["city"]),
        ]

    def __str__(self) -> str:
        loc = f"{self.latitude},{self.longitude}"
        return f"{self.user} @ {self.city or loc}"



class WeatherObservation(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="observations",
    )

    city      = models.CharField(max_length=100, null=True, blank=True)

    # Decimal = stabilny klucz; 8/9 cyfr wystarczy na świat + 4 miejsca po przecinku
    latitude  = models.DecimalField(max_digits=8, decimal_places=4)
    longitude = models.DecimalField(max_digits=9, decimal_places=4)

    date = models.DateTimeField(default=timezone.now)

    temperature               = models.FloatField(null=True)
    pressure                  = models.FloatField(null=True)  # hPa
    humidity                  = models.FloatField(null=True)  # %
    wind_speed                = models.FloatField(null=True)  # m/s
    rain_intensity            = models.FloatField(null=True)
    precipitation_probability = models.FloatField(null=True)  # %
    cloud_cover               = models.FloatField(null=True)  # %
    uv_index                  = models.FloatField(null=True)
    weather_code              = models.IntegerField(null=True)

    is_forecast = models.BooleanField(default=True)
    headache    = models.BooleanField(default=False)
    headache_prob   = models.FloatField(null=True, blank=True)

    class Meta:
        ordering = ["-date"]
        constraints = [
            # jeden użytkownik, jedna godzina, jeden punkt GPS
            models.UniqueConstraint(
                fields=["user", "date", "latitude", "longitude"],
                name="uniq_user_dt_lat_lon",
            )
        ]
        indexes = [
            models.Index(fields=["user", "date"]),
        ]

    # --- automaty: rounding + reverse-geocoding + aktualizacja LastKnownLocation
    def save(self, *args, **kwargs):
        # 1) normalizujemy współrzędne
        self.latitude  = normalize_coord(self.latitude)
        self.longitude = normalize_coord(self.longitude)

        # 2) jeśli nie mamy nazwy miasta → pobieramy po lat/lon
        if not self.city:
            self.city = reverse_geocode_city(float(self.latitude), float(self.longitude))

        super().save(*args, **kwargs)

        # 3) aktualizujemy/zakładamy LastKnownLocation użytkownika
        LastKnownLocation.objects.update_or_create(
            user     = self.user,
            defaults = {
                "latitude":  self.latitude,
                "longitude": self.longitude,
                "city":      self.city,
            },
        )

    def __str__(self) -> str:
        typ = "forecast" if self.is_forecast else "actual"
        return f"{self.user} {self.city or '–'} {self.date:%Y-%m-%d %H:%M} ({typ})"


# -- Reverse-geocoding helper --------------------------------------------
#  ❖ korzysta z geopy (Nominatim); w produkcji lepiej trzymać cache!
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderUnavailable, GeocoderTimedOut

_geolocator = Nominatim(user_agent="myapp/1.0")

def reverse_geocode_city(lat: float, lon: float) -> str:
    """
    Zwraca nazwę miasta (lub najbliższą jednostkę administracyjną).
    Gdy API niedostępne → pusty string (model poradzi sobie bez city).
    """
    try:
        loc = _geolocator.reverse((lat, lon), exactly_one=True, language="pl", zoom=10)
    except (GeocoderUnavailable, GeocoderTimedOut):
        return ""

    if not loc:
        return ""

    addr = loc.raw.get("address", {})
    return (
        addr.get("city")
        or addr.get("town")
        or addr.get("village")
        or addr.get("municipality")
        or addr.get("state")
        or ""
    )

"""class WeatherObservation(models.Model):

    city = models.CharField(max_length=100, null=True, blank=True)
    latitude = models.FloatField()
    longitude = models.FloatField()
    date = models.DateTimeField()

    temperature = models.FloatField(null=True)
    pressure = models.FloatField(null=True)  # hPa
    humidity = models.FloatField(null=True)  # %
    wind_speed = models.FloatField(null=True)  # m/s
    rain_intensity = models.FloatField(null=True)
    precipitation_probability = models.FloatField(null=True)  # %
    cloud_cover = models.FloatField(null=True)  # %
    uv_index = models.FloatField(null=True)
    weather_code = models.IntegerField(null=True)

    is_forecast = models.BooleanField(default=True)
    headache = models.BooleanField(default=False)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=['date', 'latitude', 'longitude'],
                name='uniq_dt_lat_lon',
            )
        ]
        ordering = ['-date']

    def __str__(self):
        return f"{self.date} ({'forecast' if self.is_forecast else 'actual'})"""
    



class ModelArtifact(models.Model):
    """
    Trzyma plik modelu ML + metadane i status „aktywna wersja”.
    """
    MODEL_KIND = [
        ("XGB_GLOBAL", "Global pretrain"),
        ("XGB_TRAINING_WEEKLY",  "User weekly retrain"),
        ("XGB_FINETUNE_DAILY",  "User daily 30-day fine-tune")
    ]
    kind    = models.CharField(max_length=20, choices=MODEL_KIND)
    user    = models.ForeignKey(          # ← NEW
        settings.AUTH_USER_MODEL,
        null=True, blank=True, on_delete=models.CASCADE,
        help_text="Null = model globalny"
    )

    version = models.CharField(max_length=50, unique=True)  # np. 2025-07-08-13-00
    parent  = models.ForeignKey("self", null=True, blank=True,
                                on_delete=models.SET_NULL,
                                help_text="Poprzednia wersja (fine-tune source)")
    trained_from  = models.DateTimeField()
    trained_until = models.DateTimeField()
    file          = models.FileField(upload_to="models/")
    metrics       = models.JSONField(default=dict, blank=True)
    calib_file = models.CharField(max_length=255, null=True, blank=True)
    is_active     = models.BooleanField(default=False,
                     help_text="Po jednej aktywnej wersji na kind+user")
    created_at    = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            UniqueConstraint(
                fields=["kind", "user"],
                condition=Q(is_active=True),
                name="one_active_per_kind_per_user",
            )
        ]

    def __str__(self):
        who = self.user_id or "GLOBAL"
        return f"{self.kind} | {who} | {self.version}"

    # helper
    @classmethod
    def active(cls, kind: str, user_id: int | None = None):
        """
        Zwróć pierwszy aktywny artefakt danego rodzaju.
        Jeśli kind == 'XGB_GLOBAL' => user_id ignorujemy (globalny).
        """
        qs = cls.objects.filter(kind=kind, is_active=True)
        if kind != "XGB_GLOBAL":
            qs = qs.filter(user_id=user_id)
        return qs.first()

    @classmethod
    def active_for_user(cls, user):
        """
        Kolejność priorytetów:
        1) XGB_DAILY30  → 2) XGB_WEEKLY_USER → 3) XGB_GLOBAL
        """
        for kind in ("XGB_DAILY30", "XGB_WEEKLY_USER", "XGB_GLOBAL"):
            art = cls.active(kind, None if kind == "XGB_GLOBAL" else user.id)
            if art:
                return art
        return None    # gdy jeszcze nie ma żadnego modelu