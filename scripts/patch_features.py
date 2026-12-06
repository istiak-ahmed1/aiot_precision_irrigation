from pathlib import Path
p = Path('src/aiot/features.py')
t = p.read_text(encoding='utf-8')
a = '''    df["moisture_delta3"] = df["soil_moisture"] - df["soil_moisture_lag3"]
    df["nutrient_delta1"] = df["nutrient_index"] - df["nutrient_index_lag1"]
    df["nutrient_delta7"] = df["nutrient_index"] - df["nutrient_index_lag7"]'''
b = '''    if "soil_moisture_lag3" in df.columns:
        df["moisture_delta3"] = df["soil_moisture"] - df["soil_moisture_lag3"]
    df["nutrient_delta1"] = df["nutrient_index"] - df["nutrient_index_lag1"]
    nutrient_lag = "nutrient_index_lag7" if "nutrient_index_lag7" in df.columns else "nutrient_index_lag3"
    if nutrient_lag in df.columns:
        df["nutrient_delta7"] = df["nutrient_index"] - df[nutrient_lag]'''
assert a in t
p.write_text(t.replace(a, b), encoding='utf-8')
print('ok')
