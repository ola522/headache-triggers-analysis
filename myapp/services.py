from datetime import timedelta
from django.utils import timezone
from django.db import transaction
from .models import WeatherObservation
from .features import features_extraction
from .XGB import _load_active_model, _qs_to_df

def update_forecast_probs_for_user(user_id: int):
    now = timezone.now()
    end = now + timedelta(days=3)      # ← zasięg prognozy, jak w fetch_weather2
    qs = WeatherObservation.objects.filter(
        user_id=user_id,
        date__gt=now,
        date__lte=end,
        is_forecast=True
    ).order_by("date")

    if not qs.exists():
        return 0

    model = _load_active_model(user_id)
    df    = _qs_to_df(qs)
    X     = features_extraction(df).drop(columns=["headache", "date"], errors="ignore")
    probs = model.predict_proba(X)[:, 1]

    obs_list = list(qs)
    for obs, p in zip(obs_list, probs):
        obs.headache_prob = float(p)

    with transaction.atomic():
        WeatherObservation.objects.bulk_update(obs_list, ["headache_prob"])

    return len(obs_list)