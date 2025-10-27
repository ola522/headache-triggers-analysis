import xgboost as xgb
import joblib
import pandas as pd
from django.utils import timezone
from pathlib import Path

from .models import WeatherObservation, ModelArtifact
from .features import features_extraction
from sklearn.model_selection import train_test_split

from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, classification_report

# katalog na artefakty (w kontenerze Dockera lub vol-mincie)
MODELS_PATH = Path("/mnt/data/models")
MODELS_PATH.mkdir(parents=True, exist_ok=True)


# ────────────────────────── QS ➜ DataFrame + mapowanie kolumn ────────────
def data_prep(data) -> pd.DataFrame:

    now = timezone.now()

    data = (
        WeatherObservation.objects
        .filter(is_forecast=False)      # tylko pomiary
        .filter(date__lte=now)          # nic z przyszłości
        
    )

    prognosis = (
        WeatherObservation.objects
        .filter(is_forecast=True)      # tylko pomiary
        .filter(date__lte=now)          # nic z przyszłości
        
    )

    data = pd.DataFrame(list(data.values(
        "date", "pressure", "temperature",
        "humidity", "rain_intensity", "wind_speed", "precipitation_probability", "cloud_cover", "uv_index",  "headache"
    )))

    if data.empty:
        return data

    exclude = {"data", "is_forecast", "headache"}  # kolumny, których NIE chcemy konwertować

    cols_to_convert = data.columns.difference(exclude)          # szybka operacja na indeksach

    # 2) zastosuj pd.to_numeric do wybranych kolumn
    data[cols_to_convert] = data[cols_to_convert].apply(
        pd.to_numeric, errors="coerce")

    return data



# ─────────────────────────── 1. pełny trening XGB ────────────────────────
def train_xgb_baseline() -> Path:
    qs = WeatherObservation.objects.filter(is_forecast=False)
    df = data_prep(qs)
    if df.empty:
        raise RuntimeError("Brak danych do trenowania.")

    df_ext = features_extraction(df)
    df = df_ext
    y   = df["headache"]
    X   = df.drop(columns=["headache", "date"])   # 'time' nie ma po ekstrakcji

    X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y)

    X_val,   X_test, y_val, y_test   = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)


    xgb_model = XGBClassifier(
        learning_rate=0.03,
        max_depth=7,
        n_estimators=600,
        #subsample=0.8,          # lekkie losowanie dla lepszej generalizacji
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42
    )

    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=True
    )

    y_pred_proba = xgb_model.predict_proba(X_test)[:, 1]
    y_pred       = (y_pred_proba >= 0.5).astype(int)

    AUC = roc_auc_score(y_test, y_pred_proba).round(3)
    class_report = classification_report(y_test, y_pred, digits=3)

    importance = pd.Series(xgb_model.feature_importances_,
                index=X_train.columns).sort_values(ascending=False)

    prognosis = prognosis.sort_values("date").reset_index(drop=True)
    
    p_headache = xgb_model.predict_proba(X_prog)[:, 1]

    X_prog = prognosis.drop(columns=["headache", "date"], errors="ignore")
    X_ext = df_ext.drop(
    columns=["headache", "date", "forecast", "is_forecast"],  # ← nowa kolumna do usunięcia
    errors="ignore"
    )   
    df_ext["xgb_prediction"] = (
    xgb_model.predict_proba(X_ext)[:, 1] * 100
    ).round(1)




###############################

    


    dmat = xgb.DMatrix(Xy.drop("headache", axis=1), label=Xy["headache"])

    booster = xgb.train(
        params=dict(max_depth=7, eta=0.03, objective="binary:logistic"),
        dtrain=dmat,
        num_boost_round=800,
    )

    version = timezone.now().strftime("%Y-%m-%d-%H-%M")
    path    = MODELS_PATH / f"xgb_{version}.json"
    booster.save_model(path)

    ModelArtifact.objects.update_or_create(
        kind="XGB_BASE",
        defaults=dict(
            version=version,
            parent=None,
            trained_from=df["time"].min(),
            trained_until=df["time"].max(),
            file=path,
            metrics={"auc": float(booster.eval(dmat).split(":")[1])},
            is_active=True,
        ),
    )
    return path


# ────────────────────────── 2. przyrostowy MLP ───────────────────────────
def finetune_mlp(days_back: int = 30, kind: str = "MLP_DAILY"):
    end   = timezone.now()
    start = end - timezone.timedelta(days=days_back)

    qs = WeatherObservation.objects.filter(
        is_forecast=False,
        date__gte=start,
        date__lte=end,
    )
    df = _qs_to_df(qs)
    if df.empty:
        return None  # brak nowych danych

    Xy = features_extraction(df)
    X, y = Xy.drop("headache", axis=1), Xy["headache"].values

    # aktywny model bazowy
    parent = ModelArtifact.active(kind) or ModelArtifact.active("MLP_BASE")
    if parent is None:
        raise RuntimeError("Brak modelu bazowego MLP_BASE – wytrenuj go najpierw.")

    mlp = joblib.load(parent.file.path)
    mlp.partial_fit(X, y, classes=[0, 1])

    version = end.strftime("%Y-%m-%d-%H-%M")
    path    = MODELS_PATH / f"mlp_{version}.joblib"
    joblib.dump(mlp, path)

    new_art = ModelArtifact.objects.create(
        kind=kind,
        version=version,
        parent=parent,
        trained_from=start,
        trained_until=end,
        file=path,
        metrics={"accuracy": float(mlp.score(X, y))},
        is_active=True,
    )
    parent.is_active = False
    parent.save(update_fields=["is_active"])
    return path, new_art