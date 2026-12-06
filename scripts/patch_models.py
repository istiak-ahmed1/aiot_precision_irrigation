from pathlib import Path

p = Path('src/aiot/models/fda.py')
t = p.read_text(encoding='utf-8')
a = """        self.base = LinearARXModel(alpha=self.alpha)
        self.base.fit(x_train, list(x_train.columns))"""
b = """        target_cols = {"target_theta_1d", "target_nutrient_1d", "event_theta30_2d", "event_nutrient_stress_7d", "future_theta_2d"}
        predictor_cols = [c for c in x_train.columns if c not in target_cols]
        self.base = LinearARXModel(alpha=self.alpha)
        self.base.fit(x_train, predictor_cols)"""
assert a in t
p.write_text(t.replace(a, b), encoding='utf-8')

p = Path('src/aiot/evaluation.py')
t = p.read_text(encoding='utf-8')
a = """from .features import (
    FeaturePreprocessor,
    build_features,
    feature_list_with_missing_flags,
)"""
b = """from .features import (
    FEATURE_COLUMNS,
    FeaturePreprocessor,
    build_features,
    feature_list_with_missing_flags,
)"""
assert a in t
t = t.replace(a, b)
t = t.replace('    feature_columns = list(__import__("aiot.features", fromlist=["FEATURE_COLUMNS"]).FEATURE_COLUMNS)', '    feature_columns = list(FEATURE_COLUMNS)')
p.write_text(t, encoding='utf-8')
print('patched')
