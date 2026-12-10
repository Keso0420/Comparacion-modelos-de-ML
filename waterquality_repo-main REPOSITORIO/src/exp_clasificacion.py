"""Clasificación corregida (P04, P05, P07, P10, P16, P17).

(a) Réplica corregida de clasification.py: alto/bajo por mediana **de train** sobre valores reales
    (sin ceros artificiales). Conv. mg/L: split por día; orgánicos: leave-one-day-out.
(b) Jerárquico corregido (clasification2.py): detección = numérico vs <LOQ (solo filas muestreadas)
    + nivel bajo/alto (solo detectados, mediana de train). Solo orgánicos (únicos con <LOQ).
Modelos: Patch Transformer (+ 1 token como ablación), Random Forest, Regresión logística, Dummy.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import config as C
from . import data
from .common import Timer, save_exp, save_hist
from .metrics import classification_metrics
from .splits import make_splits
from .training import classification_fold

MODELS = ["dummy", "logreg", "rf", "single_token", "patch"]


def median_labels(Y, tr):
    """Alto = 1 si > mediana(train, valores reales). NaN donde no hay valor real."""
    Yb = np.full(Y.shape, np.nan)
    for j in range(Y.shape[1]):
        v = Y[tr, j]
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        med = np.median(v)
        ok = np.isfinite(Y[:, j])
        Yb[ok, j] = (Y[ok, j] > med).astype(float)
    return Yb


def run(name, ds, Y, names, sk, hp, task_labels):
    rows, oof, hists = [], [], {}
    for f, (tr, te) in enumerate(make_splits(ds.day, sk, 5)):
        with Timer(f"{name} {sk} fold {f} (tr={len(tr)}, te={len(te)})"):
            Yb = task_labels(Y, tr)
            preds, h, _ = classification_fold(ds.X, Yb, ds.day, tr, te, sk, MODELS, seed=C.SEED + f, hp=hp)
            hists[f"{name}|{sk}|{f}"] = h
            for m, P in preds.items():
                for j, t in enumerate(names):
                    ok = np.isfinite(Yb[te, j])
                    if not ok.any():
                        continue
                    mt = classification_metrics(Yb[te, j][ok], P[ok, j]) if ok.sum() >= 5 else dict(n=int(ok.sum()))
                    rows.append(dict(exp=name, target=t, split=sk, fold=f, model=m, **mt))
                    oof.append(pd.DataFrame(dict(exp=name, target=t, split=sk, fold=f, model=m, idx=te[ok],
                                                 y=Yb[te, j][ok], score=P[ok, j])))
    oofdf = pd.concat(oof, ignore_index=True)
    for (t, m), d in oofdf.groupby(["target", "model"]):
        rows.append(dict(exp=name, target=t, split=sk, fold="pooled", model=m, **classification_metrics(d.y.values, d.score.values)))
    return rows, oofdf, hists


def main(quick: bool = False):
    C.set_seed()
    ds = data.build_lab_dataset()
    hp = dict(max_epochs=8) if quick else {}
    all_rows, oofs, hists = [], [], {}

    # (a) mediana de train, conv. mg/L por día
    r, o, h = run("clas_mgl", ds, ds.Y[:, :9].copy(), C.MG_L_TARGETS, "by_day", hp, median_labels)
    all_rows += r; oofs.append(o); hists.update(h)
    # (a) orgánicos LODO sobre filas muestreadas (solo valores numéricos)
    dso = ds.subset(np.where(ds.meta.org_sampled.values)[0])
    Yo = dso.Y[:, 9:].copy()
    r, o, h = run("clas_org", dso, Yo, C.NG_L_TARGETS, "loo_day", hp, median_labels)
    all_rows += r; oofs.append(o); hists.update(h)
    save_exp("clasificacion_mediana", all_rows, dict(models=MODELS, label="alto = > mediana de train (valores reales)",
                                                    splits=dict(mgl="by_day", org="loo_day"), quick=quick))
    pd.concat(oofs).to_csv(C.MET / "clasificacion_mediana_oof.csv", index=False)

    # (b) jerárquico
    k = len(C.NG_L_TARGETS)
    names = [f"{t}|deteccion" for t in C.NG_L_TARGETS] + [f"{t}|nivel" for t in C.NG_L_TARGETS]
    pres = np.where(dso.loq[:, 9:], 0.0, np.where(np.isfinite(Yo), 1.0, np.nan))   # filas muestreadas: numérico=1, <LOQ=0

    def hier_labels(Ycomb, tr):
        lvl = median_labels(Ycomb[:, k:], tr)
        return np.concatenate([Ycomb[:, :k], lvl], axis=1)
    Ycomb = np.concatenate([pres, Yo], axis=1)       # presencia ya binaria; Yo = valores para el nivel
    r, o, h = run("jerarquico", dso, Ycomb, names, "loo_day", hp, hier_labels)
    save_exp("clasificacion_jerarquica", r, dict(models=MODELS, splits="loo_day", n=len(dso),
                                                min_pos_neg=C.MIN_POS_NEG, quick=quick))
    o.to_csv(C.MET / "clasificacion_jerarquica_oof.csv", index=False)
    save_hist("clasificacion", {**hists, **h})


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
