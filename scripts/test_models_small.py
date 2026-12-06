import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiot.features import build_features, FeaturePreprocessor, FEATURE_COLUMNS, feature_list_with_missing_flags
from aiot.models.statistical import PersistenceModel, LinearARXModel
from aiot.models.ml import MLHGBModel
from aiot.models.fda import FDAModel
from aiot.models.dl import DLModel

df = pd.read_csv(ROOT / "data" / "smoke" / "aiot_sim_seed11.csv")
df = build_features(df, lags=(1, 2, 3), windows=(3, 7))
print("features", len(FEATURE_COLUMNS), "rows", len(df))
train = df[df["date"] < "2024-02-01"].copy()
test = df[df["date"] >= "2024-02-01"].copy()
if len(train) < 100:
    train = df.iloc[:100].copy(); test = df.iloc[100:].copy()
prep = FeaturePreprocessor(FEATURE_COLUMNS).fit(train)
train_p = prep.transform(train)
test_p = prep.transform(test)
feats = feature_list_with_missing_flags(FEATURE_COLUMNS)
for cls in (PersistenceModel, LinearARXModel, MLHGBModel, FDAModel, DLModel):
    try:
        m = cls().fit(train_p, feats)
        p = m.predict(test_p)
        print(cls.__name__, m.name, p.shape, p[["pred_theta_1d", "prob_theta30_2d", "prob_nutrient_stress_7d"]].head(3).to_dict("records"))
    except Exception as e:
        print(cls.__name__, "FAILED", type(e).__name__, e)
