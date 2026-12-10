"""Importancia espectral: permutación por bloque (Patch) y VIP (PLS). Bloques de 5 bandas = 10 nm."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import data

BLOCK = 5   # 5 bandas x 2 nm = 10 nm


def block_importance(predict_fn, Z, y, n_rep: int = 3, seed: int = C.SEED, col: int = 0):
    """Aumento de RMSE al permutar cada bloque de 10 nm en Z (ya estandarizado).

    predict_fn(Z)->(n,k) en unidades originales; y: (n,) con NaN permitido; col: salida a evaluar.
    """
    rng = np.random.RandomState(seed)
    ok = np.isfinite(y)
    Z, y = Z[ok], y[ok]
    base = np.sqrt(np.mean((predict_fn(Z)[:, col] - y) ** 2))
    out = []
    for b in range(0, Z.shape[1], BLOCK):
        incs = []
        for _ in range(n_rep):
            Zp = Z.copy()
            perm = rng.permutation(len(Z))
            Zp[:, b:b + BLOCK] = Z[perm][:, b:b + BLOCK]
            incs.append(np.sqrt(np.mean((predict_fn(Zp)[:, col] - y) ** 2)) - base)
        out.append(np.mean(incs))
    return np.array(out), float(base)


def block_table(imp_by_fold: list[np.ndarray]) -> pd.DataFrame:
    a = np.vstack(imp_by_fold)
    wl = data.WAVELENGTHS[::BLOCK]
    return pd.DataFrame({"wl_start_nm": wl, "wl_end_nm": wl + 2 * (BLOCK - 1) + 2,
                         "imp_mean": a.mean(0), "imp_sd": a.std(0)})
