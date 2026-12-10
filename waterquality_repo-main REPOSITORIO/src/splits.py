"""Splits (P07): aleatorio (solo para comparar), por día y leave-one-day-out."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, LeaveOneGroupOut

from . import config as C


def make_splits(day: np.ndarray, kind: str, n_splits: int = 5, seed: int = C.SEED):
    """Devuelve lista de (train_idx, test_idx) sobre las filas de `day`.

    blocks : KFold sin mezclar (5 bloques contiguos)  |  forward: TimeSeriesSplit (4 folds expansivos)
    random : KFold(n_splits, shuffle=True)   -> mismas filas por fold que by_day, pero mezclando días
    by_day : GroupKFold(n_splits) con grupo = fecha
    loo_day: LeaveOneGroupOut con grupo = fecha (para orgánicos: 4 folds)
    """
    n = len(day)
    idx = np.arange(n)
    if kind == "random":
        return [(a, b) for a, b in KFold(n_splits, shuffle=True, random_state=seed).split(idx)]
    if kind == "by_day":
        return [(a, b) for a, b in GroupKFold(n_splits).split(idx, groups=day)]
    if kind == "blocks":      # bloques temporales contiguos (requiere filas ordenadas por tiempo)
        return [(a, b) for a, b in KFold(n_splits, shuffle=False).split(idx)]
    if kind == "forward":     # validación hacia adelante, ventana expansiva
        from sklearn.model_selection import TimeSeriesSplit
        return [(a, b) for a, b in TimeSeriesSplit(n_splits=n_splits - 1).split(idx)]
    if kind == "loo_day":
        return [(a, b) for a, b in LeaveOneGroupOut().split(idx, groups=day)]
    raise ValueError(kind)


def inner_split(tr: np.ndarray, day: np.ndarray, kind: str, frac: float = 0.2, seed: int = C.SEED):
    """Validación interna dentro de train (P12). Por día si el split exterior es por día."""
    tr = np.asarray(tr)
    if kind == "random":
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(tr))
        nv = max(1, int(round(frac * len(tr))))
        return tr[perm[nv:]], tr[perm[:nv]]
    g = day[tr]
    if len(set(g)) < 2:
        raise ValueError("train con un solo día; no se puede validar por día")
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    a, b = next(gss.split(tr, groups=g))
    return tr[a], tr[b]
