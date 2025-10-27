import os
from datetime import datetime, timedelta, timezone
import numpy as np

# ==== KONFIG: podmień pod własny schemat =====================================
HEADACHES_TABLE = "headaches"                 # tabela ze stanem faktycznym
PREDICTIONS_TABLE = "headache_predictions"    # tabela z predykcjami
DATE_COL = "date"                             # DATE lub TIMESTAMPTZ
OCCURRED_COL = "occurred"                     # bool
YPRED_COL = "y_pred"                          # bool
YPROBA_COL = "y_proba"                        # float
# ==============================================================================

def _date_to_iso_day(d):
    """Przyjmij string ISO, date lub timestamp -> 'YYYY-MM-DD'."""
    if d is None:
        return None
    if hasattr(d, "date"):  # datetime / Timestamp
        return d.date().isoformat()
    s = str(d)
    return s.split("T")[0] if "T" in s else s

def _get_supabase_client():
    """
    Nie zmieniamy ustawień projektu: spróbuj nowego klienta (v2),
    a jeśli nie ma — użyj starego (supabase-py v1).
    """
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY")
    if not url or not key:
        raise RuntimeError("Brak SUPABASE_URL / SUPABASE_*KEY w env.")

    # v2
    try:
        from supabase import create_client  # type: ignore
        return create_client(url, key), "v2"
    except Exception:
        pass

    # v1 (supabase-py)
    try:
        from supabase_py import create_client  # type: ignore
        return create_client(url, key), "v1"
    except Exception as e:
        raise RuntimeError(
            "Nie udało się zaimportować klienta Supabase ani v2, ani v1. "
            "Zainstaluj: `pip install supabase` lub `pip install supabase-py`."
        ) from e

def _fetch_range(client, api_ver: str, table: str, cols: list[str], start_iso: str, end_iso: str):
    """
    Ujednolicony select [start,end] po kolumnie DATE_COL dla v1/v2.
    Zwraca listę dictów.
    """
    if api_ver == "v2":
        resp = (client.table(table)
                      .select(",".join(cols))
                      .gte(DATE_COL, start_iso)
                      .lte(DATE_COL, end_iso)
                      .order(DATE_COL, desc=False)
                      .execute())
        return resp.data or []
    else:  # v1
        # API jest bardzo podobne w 1.x
        resp = (client.table(table)
                      .select(",".join(cols))
                      .gte(DATE_COL, start_iso)
                      .lte(DATE_COL, end_iso)
                      .order(DATE_COL, desc=False)
                      .execute())
        # supabase-py zwykle zwraca dict {'data': [...], 'count': ...}
        return (resp.get("data") if isinstance(resp, dict) else getattr(resp, "data", None)) or []

def build_numpy_comparison(last_days: int = 90):
    """
    Pobiera ostatnie `last_days` dni z obu tabel, scala po dacie i zwraca
    tablicę NumPy o dtype:
      [('date','datetime64[D]'),('occurred','?'),('y_pred','?'),('y_proba','f8'),('correct','?')]
    """
    client, api_ver = _get_supabase_client()

    today = datetime.now(timezone.utc).date()
    start_date = today - timedelta(days=last_days)
    start_iso = start_date.isoformat()
    end_iso = today.isoformat()

    # 1) Fakty
    fact_rows = _fetch_range(
        client, api_ver, HEADACHES_TABLE, [DATE_COL, OCCURRED_COL], start_iso, end_iso
    )
    facts = {}
    for r in fact_rows:
        d_iso = _date_to_iso_day(r.get(DATE_COL))
        if d_iso:
            facts[d_iso] = bool(r.get(OCCURRED_COL))

    # 2) Predykcje
    pred_rows = _fetch_range(
        client, api_ver, PREDICTIONS_TABLE, [DATE_COL, YPRED_COL, YPROBA_COL], start_iso, end_iso
    )
    preds = {}
    for r in pred_rows:
        d_iso = _date_to_iso_day(r.get(DATE_COL))
        if d_iso:
            preds[d_iso] = (
                (None if r.get(YPRED_COL) is None else bool(r.get(YPRED_COL))),
                (None if r.get(YPROBA_COL) is None else float(r.get(YPROBA_COL))),
            )

    # 3) Zbuduj indeks dat dzień po dniu
    days = [(start_date + timedelta(days=i)).isoformat() for i in range(last_days + 1)]

    # 4) Przygotuj bufory do NumPy
    dates_np   = np.array(days, dtype="datetime64[D]")
    occurred   = np.full(len(days), np.nan, dtype="float64")   # użyjemy NaN, potem zcastujemy do maski bool
    y_pred     = np.full(len(days), np.nan, dtype="float64")
    y_proba    = np.full(len(days), np.nan, dtype="float64")
    correct    = np.full(len(days), np.nan, dtype="float64")

    for i, d in enumerate(days):
        o = facts.get(d, None)
        p = preds.get(d, (None, None))
        yp, pr = p

        if o is not None: occurred[i] = 1.0 if o else 0.0
        if yp is not None: y_pred[i]   = 1.0 if yp else 0.0
        if pr is not None: y_proba[i]  = pr
        if (o is not None) and (yp is not None):
            correct[i] = 1.0 if (o == yp) else 0.0

    # 5) Zamień NaN→maski i zbuduj structured array
    def _nan_to_bool(x):
        m = np.isnan(x)
        out = np.zeros_like(x, dtype=bool)
        out[~m] = x[~m] > 0.5
        return out, m

    occurred_b, occ_mask = _nan_to_bool(occurred)
    y_pred_b, yp_mask    = _nan_to_bool(y_pred)
    correct_b, c_mask    = _nan_to_bool(correct)

    arr = np.zeros(len(days), dtype=[
        ("date", "datetime64[D]"),
        ("occurred", "?"),     # bool
        ("y_pred", "?"),       # bool
        ("y_proba", "f8"),     # float64
        ("correct", "?"),      # bool
    ])
    arr["date"]     = dates_np
    arr["occurred"] = occurred_b
    arr["y_pred"]   = y_pred_b
    arr["y_proba"]  = y_proba
    arr["correct"]  = correct_b

    # Dla braków danych możesz dodatkowo zwrócić maski:
    masks = {
        "occurred_missing": occ_mask,
        "y_pred_missing": yp_mask,
        "correct_missing": c_mask,
        "y_proba_missing": np.isnan(y_proba),
    }
    return arr, masks

def save_numpy_comparison(path_npy="/tmp/headache_eval.npy", last_days: int = 90):
    arr, _ = build_numpy_comparison(last_days=last_days)
    np.save(path_npy, arr)
    return path_npy