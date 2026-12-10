"""Sensibilidad a hiperparámetros del Patch en mg/L (máx. 3 configuraciones, elegidas por validación interna)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import config as C
from . import data
from .common import Timer, save_exp
from .metrics import regression_metrics
from .splits import make_splits
from .training import regression_fold

CONFIGS = {"A_defecto": {}, "B_pequena_reg": dict(d_model=32, dropout=0.3, weight_decay=1e-2),
           "C_1capa_lr1e-3": dict(num_layers=1, dropout=0.2, lr=1e-3)}


def main(quick: bool = False):
    C.set_seed()
    ds = data.build_lab_dataset()
    Y = ds.Y[:, :9]
    rows = []
    for f, (tr, te) in enumerate(make_splits(ds.day, "by_day", 5)):
        res = {}
        for cname, hp in CONFIGS.items():
            with Timer(f"hparams fold {f} {cname}"):
                hp = {**hp, **(dict(max_epochs=8) if quick else {})}
                pr, h, _ = regression_fold(ds.X, Y, ds.day, tr, te, "by_day", ["patch"], seed=C.SEED + f, hp=hp)
                res[cname] = (pr["patch"], min(h["patch"]["val"]))
        sel = min(res, key=lambda k: res[k][1])
        for cname, (P, vbest) in res.items():
            for j, t in enumerate(C.MG_L_TARGETS):
                ok = np.isfinite(Y[te, j])
                m = regression_metrics(Y[te, j][ok], P[ok, j]) if ok.sum() >= 5 else dict(r2=np.nan, rmse=np.nan, n=int(ok.sum()))
                rows.append(dict(exp="hparams", target=t, split="by_day", fold=f, model="patch", config=cname,
                                 val_best=vbest, selected=(cname == sel), **m))
    save_exp("hparams_mgl", rows, dict(configs=CONFIGS, selection="min pérdida de validación interna por fold", quick=quick))


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
