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

# NOTE: MODELS_PATH is already declared above – we just reuse it here.

# ───────────────────────── constants & helpers ──────────────────────────
ROOT_USER_ID         = 1     # «bootstrap» user – has the richest history
DECAY_STEPS          = 1_000 # after this many user samples root weight → MIN_ROOT_W
MIN_ROOT_WEIGHT      = 0.10  # never go fully to zero – a tiny regulariser
RANDOM_STATE         = 42


def _qs_to_df(qs) -> pd.DataFrame:
    return pd.DataFrame(list(qs.values(
        "date", "pressure", "temperature", "humidity", "rain_intensity",
        "wind_speed", "precipitation_probability", "cloud_cover", "uv_index",
        "headache"
    )))


def _prepare_weighted_dataset(user_id: int | None, lookback_days: int | None = None) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
    """Return X, y and `sample_weight`.

    * If *user_id* is None → global training on *all* data (weights = 1).
    * Else → select last **lookback_days** of the user **PLUS** *all* root data.
      Root rows get a decaying weight: 1 → MIN_ROOT_WEIGHT.
    """
    now = timezone.now()

    user_filter = {}
    if user_id is not None:
        start = now - timezone.timedelta(days=lookback_days or 30)
        # user recent data
        user_qs = WeatherObservation.objects.filter(
            user_id=user_id,
            is_forecast=False,
            date__gte=start,
            date__lte=now,
        )
        # bootstrap data (root)
        root_qs = WeatherObservation.objects.filter(
            user_id=ROOT_USER_ID,
            is_forecast=False,
            date__lte=now,
        )
        df_user = _qs_to_df(user_qs)
        df_root = _qs_to_df(root_qs)

        # combine
        df = pd.concat([df_user.assign(_root=False), df_root.assign(_root=True)], ignore_index=True)

        if df.empty:
            return df, pd.Series(dtype=int), None  # handled by caller

        # sample weights
        n_user = (~df["_root"]).sum()
        root_w = max(MIN_ROOT_WEIGHT, 1 - n_user / DECAY_STEPS)
        weights = df["_root"].map({True: root_w, False: 1.0})
        df = df.drop(columns="_root")

    else:
        # global training: all observations, uniform weight = 1
        qs = WeatherObservation.objects.filter(is_forecast=False, date__lte=now)
        df = _qs_to_df(qs)
        weights = None

    # feature engineering (unchanged):
    df_ext = features_extraction(df)

    # Split X / y
    y = df_ext["headache"]
    X = df_ext.drop(columns=["headache", "date"], errors="ignore")
    return X, y, weights


# ─────────────────────────── 1. weekly global model ──────────────────────

def train_xgb_weekly() -> Path:
    """Full re‑train on **all** past data.  Run once a week (eg. Sun 03:00)."""
    X, y, _ = _prepare_weighted_dataset(user_id=None)

    if X.empty:
        raise RuntimeError("Brak danych do trenowania.")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y,
    )

    booster = xgb.XGBClassifier(
        learning_rate=0.03,
        max_depth=7,
        n_estimators=600,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )

    booster.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    auc = roc_auc_score(y_val, booster.predict_proba(X_val)[:, 1]).round(4)

    version = timezone.now().strftime("%Y-%m-%d-%H-%M")
    out_path = MODELS_PATH / f"xgb_weekly_{version}.json"
    booster.save_model(out_path)

    # De‑activate previous weekly model (if any)
    prev = ModelArtifact.active("XGB_WEEKLY")
    if prev:
        prev.is_active = False
        prev.save(update_fields=["is_active"])

    ModelArtifact.objects.create(
        kind="XGB_WEEKLY",
        version=version,
        parent=prev,
        trained_from=y.index.min() if hasattr(y, "index") else None,
        trained_until=y.index.max() if hasattr(y, "index") else None,
        file=out_path,
        metrics={"auc": float(auc)},
        is_active=True,
        user=None,
    )

    return out_path


# ─────────────────────────── 2. daily user fine‑tune ─────────────────────

def finetune_xgb_daily(user_id: int, days_back: int = 30):
    """Adapt the global model to a single user.

    * Training set = user’s last `days_back` days + **all** root data.
    * Root samples weight decays with the size of the user subset.
    * Each user keeps exactly *one* active XGB_DAILY model.
    """
    if user_id == ROOT_USER_ID:
        # Root user simply uses the weekly model
        return ModelArtifact.active("XGB_WEEKLY").file.path

    X, y, w = _prepare_weighted_dataset(user_id=user_id, lookback_days=days_back)

    if X.empty or y.empty:
        return None  # no data yet

    # Use the hyper‑params from the weekly model to keep parity.
    booster = xgb.XGBClassifier(
        learning_rate=0.03,
        max_depth=7,
        n_estimators=600,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )

    booster.fit(X, y, sample_weight=w, verbose=False)

    auc = roc_auc_score(y, booster.predict_proba(X)[:, 1]).round(4)

    version = timezone.now().strftime("%Y-%m-%d-%H-%M")
    out_path = MODELS_PATH / f"xgb_daily_u{user_id}_{version}.json"
    booster.save_model(out_path)

    # De‑activate previous daily model for that user, if any
    prev = ModelArtifact.objects.filter(kind="XGB_DAILY", user_id=user_id, is_active=True).first()
    if prev:
        prev.is_active = False
        prev.save(update_fields=["is_active"])

    ModelArtifact.objects.create(
        kind="XGB_DAILY",
        version=version,
        parent=prev or ModelArtifact.active("XGB_WEEKLY"),
        trained_from=(timezone.now() - timezone.timedelta(days=days_back)),
        trained_until=timezone.now(),
        file=out_path,
        metrics={"auc": float(auc)},
        is_active=True,
        user_id=user_id,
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
