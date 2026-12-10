"""Regresión multi-objetivo corregida (P04, P05, P07, P12, P17, P18).

(A) 9 objetivos mg/L, split por día (5 folds), pérdida enmascarada.
(B) 20 orgánicos en log1p, solo celdas numéricas (los <LOQ y no muestreados quedan fuera), leave-one-day-out.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import config as C
from . import data, interpret
from .common import Timer, save_exp, save_hist
from .metrics import regression_metrics
from .models import pls_vip
from .splits import make_splits
from .training import predict_nn, regression_fold

MODELS = ["dummy", "ridge", "pls", "rf", "single_token", "patch"]
IMP_TARGETS = ["lab_turbidity_ntu", "lab_doc_mg_l", "lab_nh4_mg_l"]
MIN_TEST = 5


def run_block(name, ds, Y, targets, sk, models, hp, importance_targets=()):
    n_real = {t: int(np.isfinite(Y[:, j]).sum()) for j, t in enumerate(targets)}
    rows, oof, hists = [], [], {}
    imp = {t: [] for t in importance_targets}
    vip = {t: [] for t in importance_targets}
    for f, (tr, te) in enumerate(make_splits(ds.day, sk, 5)):
        with Timer(f"{name} {sk} fold {f} (tr={len(tr)}, te={len(te)})"):
            keep = bool(importance_targets)
            preds, h, ex = regression_fold(ds.X, Y, ds.day, tr, te, sk, models, seed=C.SEED + f, hp=hp, keep=keep)
            hists[f"{name}|{sk}|{f}"] = h
            for m, P in preds.items():
                for j, t in enumerate(targets):
                    ok = np.isfinite(Y[te, j])
                    rows.append(dict(exp=name, target=t, split=sk, fold=f, model=m, n_real_total=n_real[t],
                                     **regression_metrics(Y[te, j][ok], P[ok, j]) if ok.sum() >= MIN_TEST
                                     else dict(n=int(ok.sum()), r2=np.nan, rmse=np.nan, mae=np.nan, spearman=np.nan, pearson=np.nan)))
                    if ok.any():
                        oof.append(pd.DataFrame(dict(exp=name, target=t, split=sk, fold=f, model=m, idx=te[ok],
                                                     ts=ds.ts[te][ok], y=Y[te, j][ok], pred=P[ok, j])))
            for t in importance_targets:
                j = targets.index(t)
                e = ex["patch"]
                Z = e["scaler_x"].transform(ds.X[te]).astype(np.float32)
                fn = lambda Zz, e=e: e["scaler_y"].inverse(predict_nn(e["model"], Zz, C.get_device()))
                imp[t].append(interpret.block_importance(fn, Z, Y[te, j], n_rep=3, col=j)[0])
                vip[t].append(pls_vip(ex["pls"]["model"].models[j]))
    oofdf = pd.concat(oof, ignore_index=True)
    for (t, m), d in oofdf.groupby(["target", "model"]):
        rows.append(dict(exp=name, target=t, split=sk, fold="pooled", model=m, n_real_total=n_real[t],
                         **regression_metrics(d.y.values, d.pred.values)))
    return rows, oofdf, hists, imp, vip


def main(quick: bool = False):
    C.set_seed()
    ds = data.build_lab_dataset()
    hp = dict(max_epochs=8) if quick else {}

    # (A) mg/L, split por día
    Y_mg = ds.Y[:, :9].copy()
    rows_a, oof_a, hists_a, imp, vip = run_block("mgl", ds, Y_mg, C.MG_L_TARGETS, "by_day", MODELS, hp, IMP_TARGETS)
    save_exp("regresion_mgl", rows_a, dict(models=MODELS, split="by_day", n=len(ds), targets=C.MG_L_TARGETS, quick=quick,
                                           min_real=C.MIN_REAL_VALUES, min_test=MIN_TEST))
    oof_a.to_csv(C.MET / "regresion_mgl_oof.csv", index=False)
    for t in IMP_TARGETS:
        tab = interpret.block_table(imp[t])
        tab["vip_pls_mean"] = np.vstack(vip[t]).mean(0).reshape(-1, interpret.BLOCK).mean(1)
        tab.to_csv(C.MET / f"importancia_{C.short(t)}.csv", index=False)

    # (B) orgánicos: log1p, solo numéricos, LOO por día sobre las filas muestreadas
    sel = np.where(ds.meta.org_sampled.values)[0]
    dso = ds.subset(sel)
    Y_org = np.log1p(dso.Y[:, 9:])
    rows_b, oof_b, hists_b, _, _ = run_block("organicos", dso, Y_org, C.NG_L_TARGETS, "loo_day", MODELS, hp)
    save_exp("regresion_organicos", rows_b, dict(models=MODELS, split="loo_day", n=len(dso), targets=C.NG_L_TARGETS,
                                                 transform="log1p (ng/L)", quick=quick))
    oof_b.to_csv(C.MET / "regresion_organicos_oof.csv", index=False)
    save_hist("regresion", {**hists_a, **hists_b})


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
