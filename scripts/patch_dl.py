from pathlib import Path
p = Path('src/aiot/models/dl.py')
t = p.read_text(encoding='utf-8')

# Torch: standardize regression targets.
a = """        y = np.column_stack([
            df["target_theta_1d"].to_numpy(float),
            df["target_nutrient_1d"].to_numpy(float),
            df["event_theta30_2d"].to_numpy(float),
            df["event_nutrient_stress_7d"].to_numpy(float),
        ])
        mask = np.isfinite(y)"""
b = """        y = np.column_stack([
            df["target_theta_1d"].to_numpy(float),
            df["target_nutrient_1d"].to_numpy(float),
            df["event_theta30_2d"].to_numpy(float),
            df["event_nutrient_stress_7d"].to_numpy(float),
        ])
        self.y_mean = np.nanmean(y[:, :2], axis=0)
        self.y_std = np.nanstd(y[:, :2], axis=0)
        self.y_std = np.where(self.y_std < 1e-6, 1.0, self.y_std)
        y[:, :2] = (y[:, :2] - self.y_mean) / self.y_std
        mask = np.isfinite(y)"""
assert a in t
t = t.replace(a, b)

a = """            mean = mean.numpy(); sd = np.exp(0.5 * logvar.numpy()).clip(1e-4, 1.0)
            prob = torch.sigmoid(logits).numpy()"""
b = """            mean = mean.numpy() * self.y_std + self.y_mean
            sd = (np.exp(0.5 * logvar.numpy()) * self.y_std).clip(1e-4, 1.0)
            prob = torch.sigmoid(logits).numpy()"""
assert a in t
t = t.replace(a, b)

# MLP fallback: standardize regression targets and use stronger regularization.
a = """        self.reg = []
        self.resid_sd = []
        for target in ("target_theta_1d", "target_nutrient_1d"):
            y = df[target].to_numpy(float)
            mask = np.isfinite(y)
            m = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=600, early_stopping=True,
                             random_state=self.random_state, learning_rate_init=1e-3)
            m.fit(xs[mask], y[mask])
            pred = m.predict(xs[mask])
            self.reg.append(m)
            self.resid_sd.append(float(np.std(y[mask] - pred)))"""
b = """        self.reg = []
        self.resid_sd = []
        for target in ("target_theta_1d", "target_nutrient_1d"):
            y = df[target].to_numpy(float)
            mask = np.isfinite(y)
            y_scaler = StandardScaler().fit(y[mask].reshape(-1, 1))
            ys = y_scaler.transform(y[mask].reshape(-1, 1)).ravel()
            m = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=1000, early_stopping=True,
                             random_state=self.random_state, learning_rate_init=5e-4,
                             alpha=1e-2, validation_fraction=0.2)
            m.fit(xs[mask], ys)
            pred = y_scaler.inverse_transform(m.predict(xs[mask]).reshape(-1, 1)).ravel()
            self.reg.append((m, y_scaler))
            self.resid_sd.append(float(np.std(y[mask] - pred)))"""
assert a in t
t = t.replace(a, b)

a = """        means = np.column_stack([m.predict(x) for m in self.reg])
        sds = np.column_stack([np.full(len(x), max(s, 1e-4)) for s in self.resid_sd])"""
b = """        means = np.column_stack([
            scaler.inverse_transform(model.predict(x).reshape(-1, 1)).ravel()
            for model, scaler in self.reg
        ])
        sds = np.column_stack([np.full(len(x), max(s, 1e-4)) for s in self.resid_sd])"""
assert a in t
t = t.replace(a, b)

p.write_text(t, encoding='utf-8')
print('patched dl')
