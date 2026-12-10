"""Bucle de entrenamiento con pérdida enmascarada, validación interna y early stopping (P04, P12, P13).

`regression_fold` y `classification_fold` encapsulan un fold completo: escalado ajustado SOLO con
train, validación interna (por día si el split es por día), entrenamiento de todos los modelos pedidos
y predicción sobre test. Los tres experimentos usan estas dos funciones.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from . import config as C
from .models import PerTargetClassifier, PerTargetRegressor, make_nn
from .splits import inner_split

NN_KINDS = ("single_token", "patch")


def masked_mse(pred, y, m):
    return (((pred - y) ** 2) * m).sum() / m.sum().clamp(min=1.0)


def masked_bce(logit, y, m, pos_w=None):
    l = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    if pos_w is not None:
        l = l * (1.0 + (pos_w - 1.0) * y)
    return (l * m).sum() / m.sum().clamp(min=1.0)


def fit_nn(model, Xtr, Ytr, Mtr, Xva, Yva, Mva, loss: str, hp: dict, seed: int, device,
           pos_w=None) -> dict:
    """Entrena con AdamW + early stopping sobre la pérdida de validación. Restaura el mejor estado."""
    hp = {**C.HPARAMS, **hp}
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.to(device)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    Xtr, Ytr, Mtr, Xva, Yva, Mva = map(t, (Xtr, Ytr, Mtr, Xva, Yva, Mva))
    pw = None if pos_w is None else t(pos_w)
    lf = (lambda p, y, m: masked_mse(p, y, m)) if loss == "mse" else (lambda p, y, m: masked_bce(p, y, m, pw))
    # si la validación no tiene ninguna celda válida se usa la pérdida de train para el criterio de parada
    use_train_for_stop = float(Mva.sum()) == 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    n, bs = Xtr.shape[0], hp["batch_size"]
    hist = dict(train=[], val=[], best_epoch=0)
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(hp["max_epochs"]):
        model.train()
        perm = torch.randperm(n, generator=g).to(device)
        tot, cnt = 0.0, 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            if len(b) < 2:          # evita lotes de 1 (LayerNorm/dropout ok, pero ruido inútil)
                continue
            opt.zero_grad(set_to_none=True)
            l = lf(model(Xtr[b]), Ytr[b], Mtr[b])
            l.backward()
            opt.step()
            tot += l.item() * len(b)
            cnt += len(b)
        model.eval()
        with torch.no_grad():
            vl = float(lf(model(Xva), Yva, Mva))
        hist["train"].append(tot / max(cnt, 1))
        hist["val"].append(vl)
        crit = hist["train"][-1] if use_train_for_stop else vl
        if crit < best - 1e-5:
            best, bad = crit, 0
            best_state = copy.deepcopy(model.state_dict())
            hist["best_epoch"] = ep
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["epochs_run"] = len(hist["train"])
    return hist


@torch.no_grad()
def predict_nn(model, X, device) -> np.ndarray:
    model.eval()
    x = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
    out = []
    for i in range(0, x.shape[0], 1024):
        out.append(model(x[i:i + 1024]).cpu().numpy())
    return np.concatenate(out, axis=0)


class YScaler:
    """Estandarización por columna ajustada solo con celdas finitas."""

    def fit(self, Y):
        self.mu = np.nanmean(Y, axis=0)
        self.sd = np.nanstd(Y, axis=0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        self.sd = np.where(np.isfinite(self.sd) & (self.sd > 1e-12), self.sd, 1.0)
        return self

    def transform(self, Y):
        return (Y - self.mu) / self.sd

    def inverse(self, Z):
        return Z * self.sd + self.mu


def _prep(X, tr, te):
    sx = StandardScaler().fit(X[tr])
    return sx, sx.transform(X[tr]).astype(np.float32), sx.transform(X[te]).astype(np.float32)


def regression_fold(X, Y, day, tr, te, split_kind: str, models: list[str], seed: int = C.SEED,
                    hp: dict | None = None, device=None, keep=False):
    """Entrena `models` en tr y predice te. Y: (n,k) con NaN = no usable (en la escala deseada).

    Devuelve (preds, hists, extras): preds[model] -> (len(te), k) en la escala de Y.
    """
    device = device or C.get_device()
    hp = {**C.HPARAMS, **(hp or {})}
    sx, Xtr, Xte = _prep(X, tr, te)
    ysc = YScaler().fit(Y[tr])
    preds, hists, extras = {}, {}, {}
    for name in models:
        if name in NN_KINDS:
            fit_i, val_i = inner_split(tr, day, split_kind, seed=seed)
            Xf = sx.transform(X[fit_i]).astype(np.float32)
            Xv = sx.transform(X[val_i]).astype(np.float32)
            Yf, Yv = ysc.transform(Y[fit_i]), ysc.transform(Y[val_i])
            Mf, Mv = np.isfinite(Yf).astype(np.float32), np.isfinite(Yv).astype(np.float32)
            model = make_nn(name, Y.shape[1], hp)
            h = fit_nn(model, Xf, np.nan_to_num(Yf), Mf, Xv, np.nan_to_num(Yv), Mv, "mse", hp, seed, device)
            preds[name] = ysc.inverse(predict_nn(model, Xte, device))
            hists[name] = h
            if keep:
                extras[name] = dict(model=model, scaler_x=sx, scaler_y=ysc)
        else:
            reg = PerTargetRegressor(name, seed=seed).fit(Xtr, Y[tr], groups=day[tr], cv_kind=split_kind)
            preds[name] = reg.predict(Xte)
            if keep:
                extras[name] = dict(model=reg, scaler_x=sx)
    return preds, hists, extras


def classification_fold(X, Yb, day, tr, te, split_kind: str, models: list[str], seed: int = C.SEED,
                        hp: dict | None = None, device=None, keep=False):
    """Igual que regression_fold pero Yb es binaria (0/1) con NaN = no usable. Devuelve P(clase 1)."""
    device = device or C.get_device()
    hp = {**C.HPARAMS, **(hp or {})}
    sx, Xtr, Xte = _prep(X, tr, te)
    preds, hists, extras = {}, {}, {}
    for name in models:
        if name in NN_KINDS:
            fit_i, val_i = inner_split(tr, day, split_kind, seed=seed)
            Xf = sx.transform(X[fit_i]).astype(np.float32)
            Xv = sx.transform(X[val_i]).astype(np.float32)
            Yf, Yv = Yb[fit_i], Yb[val_i]
            Mf, Mv = np.isfinite(Yf).astype(np.float32), np.isfinite(Yv).astype(np.float32)
            npos = np.nansum(Yf, axis=0)
            nneg = np.nansum(1 - Yf, axis=0)
            pw = np.clip(nneg / np.maximum(npos, 1), 0.2, 5.0).astype(np.float32)
            model = make_nn(name, Yb.shape[1], hp)
            h = fit_nn(model, Xf, np.nan_to_num(Yf), Mf, Xv, np.nan_to_num(Yv), Mv, "bce", hp, seed, device,
                       pos_w=pw)
            logit = predict_nn(model, Xte, device)
            preds[name] = 1.0 / (1.0 + np.exp(-logit))
            hists[name] = h
            if keep:
                extras[name] = dict(model=model, scaler_x=sx)
        else:
            clf = PerTargetClassifier(name, seed=seed).fit(Xtr, Yb[tr])
            preds[name] = clf.predict_proba1(Xte)
            if keep:
                extras[name] = dict(model=clf, scaler_x=sx)
    return preds, hists, extras
