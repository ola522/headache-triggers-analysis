import os
from celery import Celery

# 1) Ustaw zmienną środowiskową z ustawieniami Django
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "headachePrediction.settings")

# 2) Tworzymy aplikację Celery
app = Celery("headachePrediction")

# 3) Ładujemy konfigurację z ustawień Django (prefiks CELERY_)
app.config_from_object("django.conf:settings", namespace="CELERY")

# 4) Automatycznie wyszukujemy taski we wszystkich INSTALLED_APPS
app.autodiscover_tasks()