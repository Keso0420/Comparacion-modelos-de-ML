"""Modelos: Transformers (P06, P15) y baselines clásicos (P17).

Todos los modelos de regresión clásicos se ajustan *por objetivo* usando solo las filas con valor real
(NaN = no usable), de modo que comparten exactamente la misma máscara que los Transformers.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GroupKFold, KFold

from . import config as C


# ----------------------------------------------------------------------------
# Transformers
# ----------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    """PE sinusoidal con dropout efectivamente aplicado (P15). x: (B, T, D)."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


def _encoder(d_model, nhead, num_layers, dropout):
    layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2 * d_model, dropout=dropout,
                                       batch_first=True)
    return nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)


class SingleTokenTransformer(nn.Module):
    """Réplica del original (P06): el espectro completo -> 1 solo token (seq_len = 1)."""

    def __init__(self, n_out: int, input_dim: int = 200, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dropout: float = 0.1, **_):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model, dropout)
        self.enc = _encoder(d_model, nhead, num_layers, dropout)
        self.head = nn.Linear(d_model, n_out)

    def forward(self, x):                       # x: (B, 200)
        h = self.embed(x) * math.sqrt(self.d_model)
        h = self.pos(h.unsqueeze(1))            # (B, 1, D)
        h = self.enc(h)[:, 0]
        return self.head(h)


class PatchSpectralTransformer(nn.Module):
    """Corrección de P06: 200 bandas -> 20 patches de 10 bandas (tokens) + token CLS."""

    def __init__(self, n_out: int, input_dim: int = 200, patch: int = 10, d_model: int = 64,
                 nhead: int = 4, num_layers: int = 2, dropout: float = 0.1, **_):
        super().__init__()
        assert input_dim % patch == 0
        self.patch, self.d_model = patch, d_model
        self.n_tokens = input_dim // patch
        self.embed = nn.Linear(patch, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)
        self.pos = PositionalEncoding(d_model, dropout, max_len=self.n_tokens + 1)
        self.enc = _encoder(d_model, nhead, num_layers, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_out)

    def forward(self, x):                       # x: (B, 200)
        b = x.size(0)
        t = x.view(b, self.n_tokens, self.patch)
        h = self.embed(t) * math.sqrt(self.d_model)
        h = torch.cat([self.cls.expand(b, -1, -1), h], dim=1)
        h = self.enc(self.pos(h))
        return self.head(self.norm(h[:, 0]))


def make_nn(kind: str, n_out: int, hp: dict | None = None) -> nn.Module:
    hp = {**C.HPARAMS, **(hp or {})}
    kw = dict(d_model=hp["d_model"], nhead=hp["nhead"], num_layers=hp["num_layers"], dropout=hp["dropout"])
    if kind == "single_token":
        return SingleTokenTransformer(n_out, **kw)
    if kind == "patch":
        return PatchSpectralTransformer(n_out, patch=hp["patch"], **kw)
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Clásicos por objetivo (con NaN = no usable)
# ----------------------------------------------------------------------------
def pls_vip(pls: PLSRegression) -> np.ndarray:
    """VIP de PLS (Wold). Devuelve (n_features,)."""
    t, w, q = pls.x_scores_, pls.x_weights_, pls.y_loadings_
    p = w.shape[0]
    ss = (q ** 2).sum(axis=0) * (t ** 2).sum(axis=0)           # (n_comp,)
    wn = w / np.linalg.norm(w, axis=0, keepdims=True)
    return np.sqrt(p * (wn ** 2 @ ss) / ss.sum())


class PerTargetRegressor:
    """kind in {dummy, ridge, pls, rf}. `X` ya viene estandarizado."""

    def __init__(self, kind: str, seed: int = C.SEED, n_jobs: int = 8):
        self.kind, self.seed, self.n_jobs = kind, seed, n_jobs
        self.models: list = []
        self.n_comp: list[int | None] = []

    def _pls_ncomp(self, X, y, groups, cv_kind, max_comp=12):
        n = len(y)
        max_comp = max(1, min(max_comp, n // 3, X.shape[1]))
        if max_comp == 1:
            return 1
        if groups is not None and cv_kind != "random" and len(set(groups)) >= 3:
            folds = list(GroupKFold(min(5, len(set(groups)))).split(X, y, groups))
        else:
            folds = list(KFold(min(5, n), shuffle=True, random_state=self.seed).split(X))
        best, best_err = 1, np.inf
        for c in range(1, max_comp + 1):
            err = 0.0
            for a, b in folds:
                m = PLSRegression(n_components=min(c, len(a) - 1), scale=False).fit(X[a], y[a])
                err += float(((m.predict(X[b]).ravel() - y[b]) ** 2).sum())
            if err < best_err:
                best, best_err = c, err
        return best

    def fit(self, X, Y, groups=None, cv_kind: str = "by_day"):
        self.models, self.n_comp = [], []
        for j in range(Y.shape[1]):
            ok = np.isfinite(Y[:, j])
            Xj, yj = X[ok], Y[ok, j]
            nc = None
            if ok.sum() < 5:
                m = ("mean", float(np.nanmean(yj)) if ok.any() else 0.0)
            elif self.kind == "dummy":
                m = ("mean", float(yj.mean()))
            elif self.kind == "ridge":
                m = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(Xj, yj)
            elif self.kind == "pls":
                nc = self._pls_ncomp(Xj, yj, None if groups is None else groups[ok], cv_kind)
                m = PLSRegression(n_components=nc, scale=False).fit(Xj, yj)
            elif self.kind == "rf":
                m = RandomForestRegressor(n_estimators=300, max_features=0.33, min_samples_leaf=2,
                                          n_jobs=self.n_jobs, random_state=self.seed).fit(Xj, yj)
            else:
                raise ValueError(self.kind)
            self.models.append(m)
            self.n_comp.append(nc)
        return self

    def predict(self, X):
        out = np.zeros((X.shape[0], len(self.models)))
        for j, m in enumerate(self.models):
            if isinstance(m, tuple):
                out[:, j] = m[1]
            else:
                out[:, j] = np.ravel(m.predict(X))
        return out


class PerTargetClassifier:
    """kind in {dummy, logreg, rf}; y binaria con NaN = no usable. Devuelve P(clase 1)."""

    def __init__(self, kind: str, seed: int = C.SEED, n_jobs: int = 8):
        self.kind, self.seed, self.n_jobs = kind, seed, n_jobs
        self.models: list = []

    def fit(self, X, Y, **_):
        self.models = []
        for j in range(Y.shape[1]):
            ok = np.isfinite(Y[:, j])
            yj = Y[ok, j].astype(int)
            Xj = X[ok]
            if ok.sum() < 5 or len(np.unique(yj)) < 2 or self.kind == "dummy":
                self.models.append(("const", float(yj.mean()) if ok.any() else 0.5))
                continue
            if self.kind == "logreg":
                m = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")
            elif self.kind == "rf":
                m = RandomForestClassifier(n_estimators=300, max_features=0.33, min_samples_leaf=2,
                                           class_weight="balanced", n_jobs=self.n_jobs,
                                           random_state=self.seed)
            else:
                raise ValueError(self.kind)
            self.models.append(m.fit(Xj, yj))
        return self

    def predict_proba1(self, X):
        out = np.zeros((X.shape[0], len(self.models)))
        for j, m in enumerate(self.models):
            out[:, j] = m[1] if isinstance(m, tuple) else m.predict_proba(X)[:, 1]
        return out
