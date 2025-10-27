import pandas as pd


def features_extraction(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['date'] = (
            pd.to_datetime(df['date'].astype(str).str.strip(),utc=True,  errors='coerce') .dt.tz_convert('Europe/Warsaw'))

    df = df.sort_values('date').reset_index(drop=True)

    data = pd.DataFrame()
    data['date'] = df['date']
    data['pressure'] = df['pressure']
    data['temperature'] = df['temperature']
    data['humidity'] = df['humidity']
    data['wind_speed'] = df['wind_speed']
    data['rain_in'] = df['rain_intensity']
    data['rain_prob'] = df['precipitation_probability']
    data['clouds'] = df['cloud_cover']
    data['uv'] = df['uv_index']
    data['headache'] = df['headache']
    data['is_forecast'] = df['is_forecast']


    for h in [1, 3, 6, 12, 24]:
        data[f'pressure_lag_{h}h']  = df['pressure'].shift(h)
        data[f'pressure_diff_{h}h'] = data['pressure'] - data[f'pressure_lag_{h}h']

    for win in [3, 6, 12, 24]:
        data[f'pressure_mean_{win}h'] = data['pressure'].shift(1).rolling(win).mean()
        data[f'pressure_std_{win}h']  = data['pressure'].shift(1).rolling(win).std()

    data['pressure_mean_prev24h'] = data['pressure'].shift(1).rolling(24, min_periods=20).mean()
    data['pressure_min_prev24h']  = data['pressure'].shift(1).rolling(24, min_periods=20).min()
    data['pressure_max_prev24h']  = data['pressure'].shift(1).rolling(24, min_periods=20).max()

    daily_mean = data.groupby('date')['pressure'].mean()
    data = data.merge(daily_mean.shift(1).rename('pressure_mean_prevDay'),
                  left_on='date', right_index=True, how='left')

    low_thr, high_thr = df['pressure'].quantile([.33, .67])
    data['pressure_low_flag']  = (data['pressure'] < low_thr).astype(int)
    data['pressure_high_flag'] = (data['pressure'] > high_thr).astype(int)

    for win in [48, 72]:
        data[f'pressure_mean_{win}h'] = data['pressure'].shift(1).rolling(win).mean()

    data['mean_today-lag_6h']       = data['pressure_mean_24h'] * data['pressure_lag_6h']
    data['mean_today-diff_6h']      = data['pressure_mean_24h'] * data['pressure_diff_6h']
    data['diff_today_yest-lag_6h']  = (
        (data['pressure_mean_24h'] - data['pressure_mean_prevDay']) * data['pressure_lag_6h']
    )

    data['pressure_rate_1h']   = data['pressure'].diff()               # hPa/h
    data['temp_rate_1h']       = data['temperature'].diff()                   # °C/h
    data['humidity_rate_1h']   = data['humidity'].diff()          # %/h

    
    
    return data

def build_feature_descriptions():
    """
    Zwraca słownik {nazwa_cechy: 'opis po ludzku'}.
    Część kluczy budujemy dynamicznie, żeby nie powtarzać kodu.
    """
    desc = {
        # --- podstawowe pomiary ze stacji -----------------------
        "pressure"     : "Ciśnienie (hPa)",
        "temperature"  : "Temperatura (°C)",
        "humidity"     : "Wilgotność (%)",
        "wind_speed"   : "Prędkość wiatru (m/s)",
        "rain_in"      : "Natężenie opadów (mm/h)",
        "rain_prob"    : "Prawdopodobieństwo opadów (%)",
        "clouds"       : "Zachmurzenie (%)",
        "uv"           : "Indeks UV",
        # flagi
        "pressure_low_flag"  : "Niski front ciśnienia",
        "pressure_high_flag" : "Wysoki front ciśnienia",
    }

    # --- cechy opóźnione i różnicowe ---------------------------
    for h in (1, 3, 6, 12, 24):
        desc[f"pressure_lag_{h}h"]  = f"Ciśnienie sprzed {h} h (hPa)"
        desc[f"pressure_diff_{h}h"] = f"Zmiana ciśnienia w ciągu poprzedzających {h} h (hPa)"

    # --- statystyki kroczące ----------------------------------
    for win in (3, 6, 12, 24, 48, 72):
        desc[f"pressure_mean_{win}h"] = f"Średnie ciśnienie z ostatnich {win} h (hPa)"
        if win <= 24:            # odchylenie std wyliczasz tylko dla małych okien
            desc[f"pressure_std_{win}h"]  = f"Odchylenie ciśnienia z ostatnich {win} h"

    desc.update({
        "pressure_mean_prev24h": "Średnie ciśnienie z poprzednich 24 h",
        "pressure_min_prev24h" : "Najniższe ciśnienie w ciągu poprzednich 24 h",
        "pressure_max_prev24h" : "Najwyższe ciśnienie w ciągu poprzednich 24 h",
        "pressure_mean_prevDay": "Średnie ciśnienie z poprzedniego dnia",
        # kombinacje
        "mean_today-lag_6h"      : "Średnie ciśnienie danego dnia × ciśnienie sprzed 6 h [CECHA MIESZANA]",
        "mean_today-diff_6h"     : "Średnie ciśnienie danego dnia × zmiana ciśnienia w ciągu ostatnich 6 h [CECHA MIESZANA]",
        "diff_today_yest-lag_6h" : "Różnica średnich ciśnień (dziś-wczoraj) × ciśnienie sprzed 6 h [CECHA MIESZANA]",
        # pochodne godzinowe
        "pressure_rate_1h" : "Tempo zmiany ciśnienia (hPa/h)",
        "temp_rate_1h"     : "Tempo zmiany temperatury (°C/h)",
        "humidity_rate_1h" : "Tempo zmiany wilgotności (%/h)",
    })
    return desc


FEATURE_DESCRIPTIONS = build_feature_descriptions()