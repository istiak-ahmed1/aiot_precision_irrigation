"""Make anomaly features robust to short rolling-window configurations."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]

feat = root / "src" / "aiot" / "features.py"
t = feat.read_text(encoding="utf-8")
old = '''    df["water_balance_7d"] = (
        df["rain_forecast_7d_sum"] - 7.0 * df["et0_forecast_7d_mean"]
    )
    df["moisture_anomaly_7d"] = df["soil_moisture"] - df["soil_moisture_roll7_mean"]
    df["nutrient_anomaly_7d"] = df["nutrient_index"] - df["nutrient_index_roll7_mean"]'''
new = '''    df["water_balance_7d"] = (
        df["rain_forecast_7d_sum"] - 7.0 * df["et0_forecast_7d_mean"]
    )
    # Anomalies always use a seven-day reference, even if the caller requested
    # a shorter window set; these helper columns are not added as predictors
    # unless 7 is itself a requested window.
    for _col in ("soil_moisture", "nutrient_index"):
        _name = f"{_col}_roll7_mean"
        if _name not in df.columns:
            df[_name] = (
                df.groupby(GROUP_KEYS, group_keys=False)[_col]
                .transform(lambda s: s.shift(1).rolling(7, min_periods=2).mean())
            )
    df["moisture_anomaly_7d"] = df["soil_moisture"] - df["soil_moisture_roll7_mean"]
    df["nutrient_anomaly_7d"] = df["nutrient_index"] - df["nutrient_index_roll7_mean"]'''
assert old in t
t = t.replace(old, new)
t = t.replace('df["date"].dt.dayofyear', 'df["date"].dt.day_of_year')
feat.write_text(t, encoding="utf-8")

sim = root / "src" / "aiot" / "simulation.py"
s = sim.read_text(encoding="utf-8").replace("doy = dates.dayofyear.to_numpy()", "doy = dates.day_of_year.to_numpy()")
sim.write_text(s, encoding="utf-8")
print("patched anomaly windows and pandas date accessors")
