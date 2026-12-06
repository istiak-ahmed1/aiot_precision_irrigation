"""Deep-learning comparator.

A PyTorch LSTM/GRU is used when torch is installed. In lightweight environments
the class falls back to a scikit-learn MLP with the same multi-output probabilistic
contract, and reports the fallback name explicitly so results are never mislabelled.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..features import build_sequence_array
from .base import BaseModel, fill_prediction_frame, normal_quantiles

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


class _TorchLSTM:
    def __init__(self, seq_len: int = 14, hidden: int = 64, epochs: int = 60,
                 batch_size: int = 128, lr: float = 1e-3, random_state: int = 20261129):
        self.seq_len = seq_len
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state

    def _net(self, n_features: int):
        hidden = self.hidden
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(n_features, hidden, batch_first=True, num_layers=1)
                self.drop = nn.Dropout(0.15)
                self.mean = nn.Linear(hidden, 2)
                self.logvar = nn.Linear(hidden, 2)
                self.logits = nn.Linear(hidden, 2)

            def forward(self, x):
                out, _ = self.lstm(x)
                h = self.drop(out[:, -1, :])
                return self.mean(h), self.logvar(h), self.logits(h)
        return Net()

    def fit(self, df: pd.DataFrame, feature_columns: Sequence[str]):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        x = build_sequence_array(df, feature_columns, self.seq_len)
        n, seq, p = x.shape
        self.scaler = StandardScaler()
        flat = x.reshape(-1, p)
        self.scaler.fit(flat)
        x = self.scaler.transform(flat).reshape(n, seq, p).astype(np.float32)
        y = np.column_stack([
            df["target_theta_1d"].to_numpy(float),
            df["target_nutrient_1d"].to_numpy(float),
            df["event_theta30_2d"].to_numpy(float),
            df["event_nutrient_stress_7d"].to_numpy(float),
        ])
        self.y_mean = np.nanmean(y[:, :2], axis=0)
        self.y_std = np.nanstd(y[:, :2], axis=0)
        self.y_std = np.where(self.y_std < 1e-6, 1.0, self.y_std)
        y[:, :2] = (y[:, :2] - self.y_mean) / self.y_std
        mask = np.isfinite(y)
        # Time-ordered validation split to avoid optimistic early stopping.
        cut = int(n * 0.80)
        train_ds = TensorDataset(torch.from_numpy(x[:cut]), torch.from_numpy(y[:cut]).float(),
                                 torch.from_numpy(mask[:cut]).float())
        val_x = torch.from_numpy(x[cut:]); val_y = torch.from_numpy(y[cut:]).float()
        val_m = torch.from_numpy(mask[cut:]).float()
        loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        self.net = self._net(p)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        best_loss, best_state, patience = float("inf"), None, 0
        for epoch in range(self.epochs):
            self.net.train()
            for xb, yb, mb in loader:
                opt.zero_grad()
                mean, logvar, logits = self.net(xb)
                var = torch.exp(logvar).clamp(1e-4, 1.0)
                reg_loss = 0.5 * (logvar + (yb[:, :2] - mean).pow(2) / var)
                reg_loss = (reg_loss * mb[:, :2]).sum() / mb[:, :2].sum().clamp(min=1)
                bce = nn.functional.binary_cross_entropy_with_logits(
                    logits, torch.nan_to_num(yb[:, 2:]), reduction="none"
                )
                bce = (bce * mb[:, 2:]).sum() / mb[:, 2:].sum().clamp(min=1)
                loss = reg_loss + 0.5 * bce
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                mean, logvar, logits = self.net(val_x)
                var = torch.exp(logvar).clamp(1e-4, 1.0)
                reg_loss = 0.5 * (logvar + (val_y[:, :2] - mean).pow(2) / var)
                reg_loss = (reg_loss * val_m[:, :2]).sum() / val_m[:, :2].sum().clamp(min=1)
                bce = nn.functional.binary_cross_entropy_with_logits(
                    logits, torch.nan_to_num(val_y[:, 2:]), reduction="none"
                )
                bce = (bce * val_m[:, 2:]).sum() / val_m[:, 2:].sum().clamp(min=1)
                vloss = float(reg_loss + 0.5 * bce)
            if vloss < best_loss - 1e-5:
                best_loss, best_state, patience = vloss, {k: v.clone() for k, v in self.net.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= 10:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, df: pd.DataFrame, feature_columns: Sequence[str]):
        x = build_sequence_array(df, feature_columns, self.seq_len)
        n, seq, p = x.shape
        x = self.scaler.transform(x.reshape(-1, p)).reshape(n, seq, p).astype(np.float32)
        self.net.eval()
        with torch.no_grad():
            mean, logvar, logits = self.net(torch.from_numpy(x))
            mean = mean.numpy() * self.y_std + self.y_mean
            sd = (np.exp(0.5 * logvar.numpy()) * self.y_std).clip(1e-4, 1.0)
            prob = torch.sigmoid(logits).numpy()
        return mean, sd, prob


class _MLPFallback:
    """Shallow neural-network fallback used only when torch is unavailable."""

    def __init__(self, random_state: int = 20261129):
        self.random_state = random_state

    def fit(self, df: pd.DataFrame, feature_columns: Sequence[str]):
        self.feature_columns = list(feature_columns)
        x = df[self.feature_columns].to_numpy(float)
        self.scaler = StandardScaler().fit(x)
        xs = self.scaler.transform(x)
        self.reg = []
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
            self.resid_sd.append(float(np.std(y[mask] - pred)))
        self.clf = []
        self.rate = []
        for target in ("event_theta30_2d", "event_nutrient_stress_7d"):
            y = df[target].to_numpy(float)
            mask = np.isfinite(y)
            if len(np.unique(y[mask])) > 1:
                m = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600, early_stopping=True,
                                  random_state=self.random_state)
                m.fit(xs[mask], y[mask].astype(int))
                self.clf.append(m)
            else:
                self.clf.append(None)
            self.rate.append(float(np.mean(y[mask])) if mask.any() else 0.1)
        return self

    def predict(self, df: pd.DataFrame, feature_columns=None):
        x = self.scaler.transform(df[self.feature_columns].to_numpy(float))
        means = np.column_stack([
            scaler.inverse_transform(model.predict(x).reshape(-1, 1)).ravel()
            for model, scaler in self.reg
        ])
        sds = np.column_stack([np.full(len(x), max(s, 1e-4)) for s in self.resid_sd])
        probs = []
        for m, rate in zip(self.clf, self.rate):
            probs.append(m.predict_proba(x)[:, 1] if m is not None else np.full(len(x), rate))
        return means, sds, np.column_stack(probs)


class DLModel(BaseModel):
    name = "dl_lstm"

    def __init__(self, seq_len: int = 14, prefer_torch: bool = True):
        self.seq_len = seq_len
        self.prefer_torch = prefer_torch
        self.backend = None
        self.name = "dl_lstm" if (prefer_torch and TORCH_AVAILABLE) else "dl_mlp_fallback"

    def fit(self, train: pd.DataFrame, feature_columns: Sequence[str]) -> "DLModel":
        self.feature_columns = list(feature_columns)
        if self.prefer_torch and TORCH_AVAILABLE:
            self.backend = _TorchLSTM(seq_len=self.seq_len)
        else:
            self.backend = _MLPFallback()
        self.backend.fit(train, self.feature_columns)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.backend is None:
            raise RuntimeError("DLModel must be fitted first")
        mean, sd, prob = self.backend.predict(df, self.feature_columns)
        theta_mean, nutrient_mean = mean[:, 0], mean[:, 1]
        theta_sd, nutrient_sd = sd[:, 0], sd[:, 1]
        theta_q = normal_quantiles(theta_mean, theta_sd)
        nutrient_q = normal_quantiles(nutrient_mean, nutrient_sd)
        return fill_prediction_frame(
            len(df), theta_mean, theta_sd, theta_q,
            nutrient_mean, nutrient_sd, nutrient_q,
            prob[:, 0], prob[:, 1],
        )
