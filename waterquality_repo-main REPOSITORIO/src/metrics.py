"""Métricas de regresión y clasificación (P10: AUC sobre puntajes continuos)."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score, roc_auc_score)


def regression_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    n = len(y)
    out = dict(n=n, r2=np.nan, rmse=np.nan, mae=np.nan, spearman=np.nan, pearson=np.nan)
    if n < 2:
        return out
    out["rmse"] = float(np.sqrt(mean_squared_error(y, p)))
    out["mae"] = float(mean_absolute_error(y, p))
    if np.ptp(y) > 0:
        out["r2"] = float(r2_score(y, p))
        if np.ptp(p) > 0:
            out["spearman"] = float(stats.spearmanr(y, p)[0])
            out["pearson"] = float(stats.pearsonr(y, p)[0])
    return out


def classification_metrics(y: np.ndarray, score: np.ndarray, thr: float = 0.5) -> dict:
    """`score` es continuo (probabilidad o predicción de regresión). F1 usa `score > thr`."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, float)
    ok = np.isfinite(score)
    y, score = y[ok], score[ok]
    pred = (score > thr).astype(int)
    out = dict(n=len(y), n_pos=int(y.sum()), n_neg=int((1 - y).sum()), auc=np.nan, f1=np.nan,
               acc=np.nan, bacc=np.nan, tn=0, fp=0, fn=0, tp=0)
    if len(y) == 0:
        return out
    out["acc"] = float(accuracy_score(y, pred))
    out["f1"] = float(f1_score(y, pred, zero_division=0))
    cm = confusion_matrix(y, pred, labels=[0, 1])
    out.update(tn=int(cm[0, 0]), fp=int(cm[0, 1]), fn=int(cm[1, 0]), tp=int(cm[1, 1]))
    if len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, score))
        out["bacc"] = float(balanced_accuracy_score(y, pred))
    return out
