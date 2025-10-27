import xgboost as xgb
import joblib
import pandas as pd
from django.utils import timezone
from pathlib import Path
from django.conf import settings

from .models import WeatherObservation, ModelArtifact
from .features import features_extraction
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from django.db.models import Min, Max
from datetime import datetime
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from typing import Callable

MODELS_PATH = Path(settings.MEDIA_ROOT) / settings.MODELS_SUBDIR
MODELS_PATH.mkdir(parents=True, exist_ok=True)

# ───────────────────────── constants & helpers ──────────────────────────
ROOT_USER_ID         = 1     # «bootstrap» user – has the richest history
RANDOM_STATE         = 42
#MODELS_PATH = Path("/mnt/data/models")
#MODELS_PATH.mkdir(parents=True, exist_ok=True)
KIND_XGB_GLOBAL = "XGB_GLOBAL"
NUMERIC = [
    "pressure", "temperature", "humidity",
    "rain_intensity", "wind_speed",
    "precipitation_probability", "cloud_cover", "uv_index",
    "headache", "headache_prob",
]

def _load_active_model(user_id: int) -> xgb.XGBClassifier:

    for kind in ("XGB_DAILY30", "XGB_WEEKLY_USER", "XGB_GLOBAL"):
        art = ModelArtifact.active(kind,
                                   None if kind == "XGB_GLOBAL" else user_id)
        if art:
            model = xgb.XGBClassifier()
            model.load_model(art.file.path)      # MEDIA_ROOT/models/…
            return model
    raise RuntimeError("Brak aktywnego modelu dla użytkownika.")

def load_model_and_calibrator(artifact: ModelArtifact) -> tuple[xgb.XGBClassifier, Callable | None]:
    model = xgb.XGBClassifier()
    model.load_model(artifact.file.path)
    calib = None
    if artifact.calib_file:
        calib_path = Path(settings.MEDIA_ROOT) / artifact.calib_file
        if calib_path.exists():
            calib = joblib.load(calib_path)
    return model, calib


def _qs_to_df(qs) -> pd.DataFrame:
    df = pd.DataFrame(list(qs.values(
        "date", *NUMERIC, "is_forecast"      # is_forecast zostawiamy jako bool
    )))

    # 1) rzutowanie tekstów / None → NaN
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric, errors="coerce")

    # 2) imputacja medianą kolumn
    median_vals = df[NUMERIC].median()
    df[NUMERIC] = df[NUMERIC].fillna(median_vals)

    return df


def data_prep(user_id: int, window_days: int | None, min_required: int) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, dict[str, float] | None]:

    now = timezone.now()

    user_q = WeatherObservation.objects.filter(
        user_id=user_id, date__lte=now
    )
    if window_days:
        user_q = user_q.filter(date__gte=now - timezone.timedelta(days=window_days))
    df_user = _qs_to_df(user_q)

    # ---  B. czy trzeba dociągnąć roota?  ---
    need_root = df_user["date"].nunique() < min_required
    df_root = pd.DataFrame()
    if need_root and user_id != ROOT_USER_ID:
        root_q = WeatherObservation.objects.filter(
            user_id=ROOT_USER_ID, is_forecast=False, date__lte=now
        )
        df_root = _qs_to_df(root_q)

    # ---  C. łączymy i wyliczamy wagi ---
    df = pd.concat(
        [df_user.assign(_root=False), df_root.assign(_root=True)],
        ignore_index=True
    )
    if df.empty:
        return df, pd.Series(dtype=int), None, None   
    
    n_user = (~df["_root"]).sum()
    n_root = (df["_root"]).sum()
    stats  = {
        "pct_user": round(n_user / (n_user + n_root), 3),
        "pct_root": round(n_root / (n_user + n_root), 3),
        "n_user":   int(n_user),
        "n_root":   int(n_root),
    }

    n_user = (~df["_root"]).sum()
    root_w = max(0.2, 1 - n_user / 90)          # wygaszanie roota
    root_weights = df["_root"].map({True: root_w, False: 1.0})

    age_days = (now - pd.to_datetime(df["date"])).dt.days.clip(lower=0)
    recency_w = 1 - ((age_days - 90).clip(lower=0) / 90)   # 0-90d:1  | 90-180d:↘  | >180d:0
    recency_weights = recency_w.clip(lower=0.2)

    weights = root_weights * recency_weights
    df = df.drop(columns="_root")

    # ---  D. featury + X/y ---
    df_ext = features_extraction(df)
    df_ext["headache"] = (
    df_ext["headache"]
        .astype("float")
        .fillna(0)           # brak wpisu = brak bólu
        .astype("int8")      # gwarantuje typ binarny
)
    y = df_ext["headache"]
    X = df_ext.drop(columns=["headache", "date", "is_forecast"], errors="ignore")
    return X, y, weights, stats



def _train_and_store(
    X: pd.DataFrame,
    y: pd.Series,
    sample_w: pd.Series | None,
    *,                         # --- keyword-only ---
    trained_from: datetime | None,
    trained_until: datetime | None,
    kind: str,
    file_prefix: str,
    user_id: int | None,
    parent_fallback_kind: str = KIND_XGB_GLOBAL,
    val_split: float = 0.20,
    data_stats: dict | None = None,
) -> Path:
    """
    Trenuje model XGB, zapisuje .json i rejestruje w ModelArtifact.
    """
    if X.empty:
        raise RuntimeError("Brak danych do trenowania.")

    # 1. train / val split ------------------------------------------------
    if val_split and len(X) >= 10:
        X_tr, X_val, y_tr, y_val, w_tr, w_val = train_test_split(
            X, y, sample_w, test_size=val_split,
            random_state=RANDOM_STATE, stratify=y,
        )
    else:  # mały zbiór
        X_tr, y_tr, w_tr = X, y, sample_w
        X_val = y_val = w_val = None

    # 2. trening ----------------------------------------------------------
    booster = xgb.XGBClassifier(
        learning_rate=0.03, max_depth=7, n_estimators=600,
        colsample_bytree=0.8, eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    booster.fit(
        X_tr, y_tr,
        sample_weight=w_tr,
        eval_set=[(X_val, y_val)] if X_val is not None else None,
        verbose=False,
    )

    calib = None
    brier_before = None
    brier_after  = None

    if X_val is not None:
        brier_before = brier_score_loss(y_val, booster.predict_proba(X_val)[:, 1])

        calib = CalibratedClassifierCV(
            booster, method="sigmoid", cv="prefit"
        ).fit(X_val, y_val)

        brier_after = brier_score_loss(y_val, calib.predict_proba(X_val)[:, 1])

    # 3. metryka ----------------------------------------------------------
    auc = roc_auc_score(
        y_val if X_val is not None else y_tr,
        booster.predict_proba(X_val if X_val is not None else X_tr)[:, 1]
    ).round(4)

    # 4. zapis pliku ------------------------------------------------------
    version   = timezone.now().strftime("%Y-%m-%d-%H-%M")
    fname     = f"{file_prefix}_{version}.json"       # tylko nazwa
    out_path  = MODELS_PATH / fname                   # pełna ścieżka na dysku
    booster.save_model(out_path)
    calib_path = None
    if calib is not None:
        calib_path = out_path.with_suffix(".platt.pkl")   # …/xgb_…json → …pkl
        joblib.dump(calib, calib_path)
    
    file_name = f"models/{fname}"

    # 5. ModelArtifact ----------------------------------------------------
    prev = ModelArtifact.objects.filter(
        kind=kind, user_id=user_id, is_active=True
    ).first()
    if prev:
        prev.is_active = False
        prev.save(update_fields=["is_active"])

    fallback = ModelArtifact.active(parent_fallback_kind)

    metrics       = {
            "auc":     float(auc),
            "brier_before": float(brier_before) if brier_before else None,
            "brier_after":  float(brier_after)  if brier_after  else None,}
    if data_stats:
        metrics.update(data_stats)

    ModelArtifact.objects.create(
        kind          = kind,
        version       = version,
        parent        = prev or fallback,
        trained_from  = trained_from,
        trained_until = trained_until,
        file          = file_name,
        metrics       = metrics,
        calib_file    = calib_path.name if calib_path else None,
        
        is_active     = True,
        user_id       = user_id,
    )
    return out_path


def train_xgb_daily_30d(user_id: int) -> Path:
    qs = WeatherObservation.objects.filter(
        user_id=user_id, date__range=(timezone.now() - timezone.timedelta(days=30), timezone.now())
    )
    df = _qs_to_df(qs)
    first_date = df["date"].min()
    last_date  = df["date"].max()

    # dotychczasowe przetwarzanie
    X, y, w, stats = data_prep(user_id, window_days=30, min_required=30)

    return _train_and_store(
        X, y, w,
        data_stats=stats,
        trained_from=first_date,
        trained_until=last_date,
        kind="XGB_DAILY30",
        file_prefix=f"xgb_daily30_u{user_id}",
        user_id=user_id,
        parent_fallback_kind=KIND_XGB_GLOBAL,
    )


def train_xgb_weekly_full(user_id: int) -> Path:
    qs = WeatherObservation.objects.filter(user_id=user_id, date__lt=timezone.now())
    df = _qs_to_df(qs)
    first_date = df["date"].min()
    last_date  = df["date"].max()

    X, y, w, stats = data_prep(user_id, window_days=30, min_required=30)

    return _train_and_store(
        X, y, w,
        data_stats=stats,
        trained_from=first_date,
        trained_until=last_date,
        kind="XGB_WEEKLY_USER",
        file_prefix=f"xgb_weekly_u{user_id}",
        user_id=user_id,
        parent_fallback_kind=KIND_XGB_GLOBAL,
    )

def train_xgb_global_root() -> Path:
    """Jednorazowy pre-train na wszystkich danych użytkownika ROOT_USER_ID."""
    qs_root = WeatherObservation.objects.filter(
        user_id=ROOT_USER_ID, date__lt=timezone.now()
    )
    if not qs_root.exists():
        raise RuntimeError("Root user ma pustą bazę!")

    # ---------- 1.  DataFrame ------------------------------------------
    df = _qs_to_df(qs_root)
    df_ext = features_extraction(df)
    y  = df_ext["headache"]
    X  = df_ext.drop(columns=["headache", "date"], errors="ignore")

    # ---------- 2.  Trenowanie -----------------------------------------
    booster = xgb.XGBClassifier(
        learning_rate=0.03, max_depth=7, n_estimators=600,
        colsample_bytree=0.8, eval_metric="logloss",
        random_state=RANDOM_STATE,
    ).fit(X, y)

    # ---------- 3.  Zapis modelu ---------------------------------------
    version  = timezone.now().strftime("%Y-%m-%d-%H-%M")
    fname    = f"xgb_global_{version}.json"
    out_path = MODELS_PATH / fname
    booster.save_model(out_path)

    # ---------- 4.  Zakres trenowania (daty) ---------------------------
    dr = qs_root.aggregate(first=Min("date"), last=Max("date"))

    # ---------- 5.  Artefakt w bazie -----------------------------------
    prev = ModelArtifact.active("XGB_GLOBAL")
    if prev:
        prev.is_active = False
        prev.save(update_fields=["is_active"])

    ModelArtifact.objects.create(
        kind          = "XGB_GLOBAL",
        version       = version,
        parent        = None,
        trained_from  = dr["first"],
        trained_until = dr["last"],
        file          = f"models/{fname}",
        metrics       = {},          # tu można dodać AUC z cross-val
        is_active     = True,
        user          = None,
    )
    return out_path

# ─────────────────────────── Celery Beat sample ─────────────────────────
"""
# celery.py (excerpt)
from celery.schedules import crontab

CELERY_BEAT_SCHEDULE = {
    # 1) Global weekly refresher – Sun 03:00
    "xgb-weekly": {
        "task": "ml.tasks.train_xgb_weekly",
        "schedule": crontab(hour=3, minute=0, day_of_week="sun"),
    },
    # 2) Daily personalisation for each active user – 02:30
    "xgb-daily": {
        "task": "ml.tasks.finetune_all_users_xgb_daily",
        "schedule": crontab(hour=2, minute=30),
    },
}
"""

# In `ml/tasks.py` you would have a helper that loops over all users:
"""
from celery import shared_task
from django.contrib.auth import get_user_model

User = get_user_model()

@shared_task
def train_xgb_weekly():
    from .training_xgb import train_xgb_weekly as _run
    _run()

@shared_task
def finetune_all_users_xgb_daily():
    from .training_xgb import finetune_xgb_daily as _run
    for uid in User.objects.values_list("id", flat=True):
        _run(uid)
"""
