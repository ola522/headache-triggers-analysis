from django.shortcuts import render, redirect
from django.utils import timezone
from datetime import datetime, time, timedelta, timezone as dt_tz
from .models import WeatherObservation, LastKnownLocation
from .forms import HeadacheForm

from decimal import Decimal
from django.contrib.auth.decorators import login_required

from myapp.forms import HeadacheForm
from myapp.models import WeatherObservation, ModelArtifact, normalize_coord
from .forms import RegisterForm
from django.contrib.auth import login
import xgboost as xgb
import numpy as np
from django.db import transaction
from django.utils.formats import date_format

from .features   import features_extraction, FEATURE_DESCRIPTIONS
from .XGB        import _qs_to_df, load_model_and_calibrator

import shap, matplotlib.pyplot as plt
from pathlib import Path
from django.shortcuts import render, redirect
from django.conf import settings
from sklearn.metrics import brier_score_loss
import io, base64
import json
from django.core.paginator import Paginator
from django.utils.timezone import now, make_aware, get_current_timezone
from django.utils.dateparse import parse_date
from django.db.models import Count
from collections import Counter




# Create your views here.

def landing(request):
    if request.user.is_authenticated:
        return redirect("home")
    return redirect("login")

def register(request):
    form = RegisterForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        user = form.save()
        login(request, user)                # autologowanie
        return redirect("home")
    return render(request, "register.html", {"form": form})


def _load_active_model(user_id: int) -> xgb.XGBClassifier:
    """DAILY30 → WEEKLY_USER → XGB_GLOBAL."""
    for kind in ("XGB_DAILY30", "XGB_WEEKLY_USER", "XGB_GLOBAL"):
        art = ModelArtifact.active(kind, user_id if kind != "XGB_GLOBAL" else None)
        if art:
            model = xgb.XGBClassifier()
            model.load_model(art.file.path)   # MEDIA_ROOT/models/…
            return model
    raise RuntimeError("Brak aktywnego modelu.")

BASE_WINDOW = 30      # dni

def _baseline_prob(user, ref_dt):
    start = ref_dt - timedelta(days=BASE_WINDOW)
    return (WeatherObservation.objects
            .filter(user=user,
                    date__range=(start, ref_dt),
                    headache=True)
            .count() /
            max(1,
                WeatherObservation.objects
                .filter(user=user, date__range=(start, ref_dt))
                .count()))


def home(request):
    if not request.user.is_authenticated:
        return redirect("login")

    user = request.user
    now  = timezone.now()

    # 1) który dzień pokazać?  0=today, 1=+1, 2=+2  (GET ?d=1)
    offset = int(request.GET.get("d", "0"))
    offset = max(0, min(offset, 2))                # tylko 0-2

    day_start = (now + timedelta(days=offset)).replace(
        hour=0, minute=0, second=0, microsecond=0)
    day_end   = day_start + timedelta(days=1)

    qs = (WeatherObservation.objects
          .filter(user=user, date__range=(day_start, day_end))
          .order_by("date"))

    # 2) jeśli mamy obserwacje → przelicz prawdopodobieństwa
    if qs.exists():
        art = ModelArtifact.active_for_user(user)
        model, calib = load_model_and_calibrator(art)

        df = _qs_to_df(qs)
        X  = features_extraction(df).drop(
                 columns=["headache", "date"], errors="ignore")

        # dopasuj cechy (gdy stary model nie zna is_forecast)
        if "is_forecast" in X.columns and "is_forecast" not in model.feature_names_in_:
            X = X.drop(columns=["is_forecast"], errors="ignore")

        p_raw = model.predict_proba(X)[:, 1]
        probs = calib.predict_proba(X)[:, 1] if calib else p_raw

        # zapis jedną transakcją
        obs_list = list(qs)
        for obs, p in zip(obs_list, probs):
            obs.headache_prob = float(p)
        with transaction.atomic():
            WeatherObservation.objects.bulk_update(
                obs_list, ["headache_prob"])

    chart_labels = [date_format(o.date, "H:i") for o in qs]
    chart_values = [round((o.headache_prob or 0.0) * 100.0, 2) for o in qs]

    chart_json = json.dumps(
        {"labels": chart_labels, "values": chart_values},
        ensure_ascii=False,
    )
    
    day_label = date_format(day_start, "d.m, l")

    art = ModelArtifact.active("XGB_DAILY30", request.user.id) \
          or ModelArtifact.active("XGB_WEEKLY_USER", request.user.id)

    pct_user = art.metrics.get("pct_user")    # np. 0.74
    pct_root = art.metrics.get("pct_root")    # np. 0.26

    ctx = {
    "forecast_rows": qs,
    "offset": offset,
    "day_offsets": (0, 1, 2),
    "day_label": day_label,

    "chart_json": chart_json,
    "has_points": any(v is not None for v in chart_values),

    # statystyki
    "pct_user": round(pct_user * 100, 1) if pct_user is not None else None,
    "pct_root": round(pct_root * 100, 1) if pct_root is not None else None,
    }

    return render(request, "home.html", ctx)

"""def home(request):
    return render(request, 'home.html')"""

def newdata(request):
    form = HeadacheForm(request.POST or None)

    if request.method == "POST" and form.is_valid():
        date       = form.cleaned_data["date"]
        start_hour = form.cleaned_data["start_hour"]
        end_hour   = form.cleaned_data["end_hour"]
        lat_dec    = Decimal(form.cleaned_data["latitude"])
        lon_dec    = Decimal(form.cleaned_data["longitude"])

        # 1) ➜ utwórz (lub zaktualizuj) lokalizację użytkownika
        loc, _ = LastKnownLocation.objects.get_or_create(user=request.user)
        loc.latitude  = lat_dec
        loc.longitude = lon_dec
        loc.city      = form.cleaned_data.get("city", "")      # opcjonalnie
        loc.save(update_fields=["latitude", "longitude", "city", "updated_at"])

        # 2) ➜ zapis bólu głowy + ewentualne tworzenie rekordu pogodowego
        lat = normalize_coord(lat_dec)
        lon = normalize_coord(lon_dec)

        for hour in range(start_hour, end_hour + 1):
            dt = datetime.combine(date, time(hour=hour, tzinfo=dt_tz.utc))

            # jeden rekord pogody na godzinę
            obs, _ = WeatherObservation.objects.update_or_create(
                user=request.user,
                date=dt,
                latitude=lat,
                longitude=lon,
                defaults={"is_forecast": False},
            )
            # nadpisujemy tylko pole headache
            obs.headache = True
            obs.save(update_fields=["headache"])

        return redirect("newdata")

    return render(request, "newdata.html", {"form": form})


"""def newdata(request):
    form = HeadacheForm(request.POST or None)

    if request.method == "POST" and form.is_valid():
        date       = form.cleaned_data["date"]
        start_hour = form.cleaned_data["start_hour"]
        end_hour   = form.cleaned_data["end_hour"]
        lat        = normalize_coord(form.cleaned_data["latitude"])
        lon        = normalize_coord(form.cleaned_data["longitude"])

        for hour in range(start_hour, end_hour + 1):
            dt = datetime.combine(date, time(hour=hour, tzinfo=timezone.utc))
            # jeśli rekord nie istnieje → możesz go stworzyć, żeby nie zgubić headache
            WeatherObservation.objects.update_or_create(
                user       = request.user,
                date       = dt,
                latitude   = lat,
                longitude  = lon,
                defaults   = {"is_forecast": False},
            )
            WeatherObservation.objects.filter(
                user=request.user,
                date=dt,
                latitude=lat,
                longitude=lon,
            ).update(headache=True)

        return redirect("newdata")

    return render(request, "newdata.html", {"form": form})"""

PL_WEEKDAYS = ["poniedziałek", "wtorek", "środa", "czwartek", "piątek", "sobota", "niedziela"]


def history(request):
    tz = get_current_timezone()
    since = (now().astimezone(tz) - timedelta(days=90)).replace(hour=0, minute=0, second=0, microsecond=0)

    qs = (WeatherObservation.objects
          .filter(user=request.user, headache=True, date__gte=since)
          .order_by("date"))

    days = [(since + timedelta(days=i)).date() for i in range(91)]
    labels_y = [d.strftime("%d.%m") for d in days]

    segments = []
    days_with_headache = set()
    for e in qs:
        t = e.date.astimezone(tz)
        day_idx = (t.date() - days[0]).days
        if 0 <= day_idx < len(days):
            days_with_headache.add(t.date())
            y = day_idx
            x1 = max(0.0, t.hour + t.minute / 60.0 - 40.0/60.0)
            x2 = min(24.0, t.hour + t.minute / 60.0 + 40.0/60.0)

            # dodajemy date_str i time_str do punktów
            date_str = t.strftime("%Y-%m-%d")
            time_str = t.strftime("%H:%M")

            segments.append({"x": x1, "y": y, "date": date_str, "time": time_str})
            segments.append({"x": x2, "y": y, "date": date_str, "time": time_str})
            segments.append({"x": None, "y": None})  # separator

    weekday_counter = Counter()
    hour_counter = Counter()
    for e in qs:
        t = e.date.astimezone(tz)
        weekday_counter.update([t.weekday()])
        hour_counter.update([t.hour])

    top_weekday = PL_WEEKDAYS[weekday_counter.most_common(1)[0][0]] if weekday_counter else "—"
    top_hour = hour_counter.most_common(1)[0][0] if hour_counter else None

    context = {
        "labels_y": labels_y,
        "segments": segments,
        "stats": {
            "days_with_headache": len(days_with_headache),
            "top_weekday": top_weekday,
            "top_hour": top_hour,
        }
    }
    return render(request, 'history.html', context)


def _fig_to_base64():
    """Zamienia bieżącą figurę matplotlib na string base64 PNG."""
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

def stats(request):
    if not request.user.is_authenticated:
        return redirect("login")

    user = request.user
    now  = timezone.now()

    # 1) ostatnie 7 dni danych
    qs = (WeatherObservation.objects
          .filter(user=user, date__gte=now - timedelta(days=7))
          .order_by("-date")[:500])
    if not qs:
        return render(request, "stats.html", {"msg": "Brak danych"})

    df   = _qs_to_df(qs)
    Xdf  = features_extraction(df).drop(
              columns=["headache", "date", "is_forecast"], errors="ignore")
    y    = df["headache"].fillna(0).astype("int8")

    # 2) model + kalibrator
    art = ModelArtifact.active_for_user(user)
    model, calib = load_model_and_calibrator(art)

    # 3) SHAP – wylicz
    explainer  = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(Xdf, check_additivity=False)

    # 3a) Top-5 cech wg |SHAP|
    mean_abs   = abs(shap_vals).mean(axis=0)
    top_idx    = mean_abs.argsort()[::-1][:5]
    top_feats  = [Xdf.columns[i] for i in top_idx]
    top_pairs  = [(feat, round(mean_abs[i], 4), FEATURE_DESCRIPTIONS.get(feat, feat)) for feat, i in zip(top_feats, top_idx)]

    # 3b) Dependence-ploty dla 3 pierwszych cech
    dep_imgs = []
    for feat in top_feats:
        shap.dependence_plot(
            feat, shap_vals, Xdf,
            interaction_index=None, show=False)
        ax = plt.gca()
        ax.set_xlabel('')
        ax.set_ylabel('')

        # ► opcjonalnie powiększ sam rysunek (np. 4×3 cala)
        plt.gcf().set_size_inches(4, 3)

        # ► zapisz (cecha, obraz b64) zamiast samego obrazu
        desc = FEATURE_DESCRIPTIONS.get(feat, feat)   # jeśli brak – pokaż surową nazwę
        dep_imgs.append((feat, _fig_to_base64(), desc))
        plt.clf() 

    # 4) Brier-score
    p = model.predict_proba(Xdf)[:, 1]
    if calib:
        p = calib.predict_proba(Xdf)[:, 1]
    brier = round(brier_score_loss(y, p), 4)

    ctx = {
        "pairs":      top_pairs,        # lista (cecha, |SHAP|)
        "dep_imgs":   dep_imgs,         # 3 obrazki b64
        "brier":      brier,
        "n_rows":     len(Xdf),
        "model_ver":  art.version,
    }
    return render(request, "stats.html", ctx)