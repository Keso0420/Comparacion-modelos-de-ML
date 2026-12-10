"""Experimento de turbidez del sensor (P07, P10, P11, P12): regresión + clasificación por extremos + clasificador directo."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import config as C
from . import data, interpret
from .common import Timer, save_exp, save_hist
from .metrics import classification_metrics, regression_metrics
from .splits import make_splits
from .training import classification_fold, predict_nn, regression_fold

REG_MODELS = ["dummy", "ridge", "pls", "rf", "single_token", "patch"]
CLS_MODELS = ["logreg", "rf", "single_token", "patch"]
LOW, HIGH = 50.0, 150.0
SPLITS = ["random", "by_day"]


def ext_labels(y, lo, hi):
    """1 = alto (> hi), 0 = bajo (< lo), NaN = zona intermedia (excluida, como en el paper)."""
    out = np.full(len(y), np.nan)
    out[y < lo] = 0
    out[y > hi] = 1
    return out


def main(quick: bool = False):
    C.set_seed()
    ds = data.build_turbidity_dataset()
    X, y, day = ds.X, ds.Y[:, 0], ds.day
    eda = json.loads((C.MET / "eda_stats.json").read_text())["F07"]   # requiere haber corrido src.eda
    lo_fnu, hi_fnu = float(eda["thr50_ntu_in_fnu"]), float(eda["thr150_ntu_in_fnu"])
    hp = dict(max_epochs=8) if quick else {}
    reg_rows, cls_rows, oof, hists, imps = [], [], [], {}, {}
    imp_nn, imp_vip, imp_rows = [], [], []

    for sk in SPLITS:
        splits = make_splits(day, sk, 5)
        for f, (tr, te) in enumerate(splits):
            with Timer(f"{sk} fold {f} (tr={len(tr)}, te={len(te)})"):
                keep = sk == "by_day"
                preds, h, ex = regression_fold(X, y[:, None], day, tr, te, sk, REG_MODELS, seed=C.SEED + f,
                                               hp=hp, keep=keep)
                hists[f"reg|{sk}|{f}"] = h
                for m, p in preds.items():
                    p = p[:, 0]
                    base = dict(exp="turbidez", target="turbimax_turbidity_fnu", split=sk, fold=f, model=m)
                    reg_rows.append({**base, "task": "regresion", **regression_metrics(y[te], p)})
                    oof.append(pd.DataFrame(dict(split=sk, fold=f, model=m, idx=te, ts=ds.ts[te], y=y[te], pred=p)))
                    for tag, lo, hi in (("ext_50_150", LOW, HIGH), ("ext_fnu_conv", lo_fnu, hi_fnu)):
                        lab = ext_labels(y[te], lo, hi)
                        ok = np.isfinite(lab)
                        cls_rows.append({**base, "task": f"umbral_regresion_{tag}", "n_test_ext": int(ok.sum()),
                                         **classification_metrics(lab[ok], p[ok], thr=hi)})
                # clasificador directo entrenado como en el paper (excluye la zona 50-150)
                yb = ext_labels(y, LOW, HIGH)[:, None]
                cp, ch, _ = classification_fold(X, yb, day, tr, te, sk, CLS_MODELS, seed=C.SEED + f, hp=hp)
                hists[f"cls|{sk}|{f}"] = ch
                lab = ext_labels(y[te], LOW, HIGH)
                ok = np.isfinite(lab)
                for m, p in cp.items():
                    base = dict(exp="turbidez", target="turbimax_turbidity_fnu", split=sk, fold=f, model=m)
                    cls_rows.append({**base, "task": "clasificador_directo", "n_test_ext": int(ok.sum()),
                                     **classification_metrics(lab[ok], p[ok, 0], thr=0.5)})
                    oof.append(pd.DataFrame(dict(split=sk, fold=f, model=m + "_directo", idx=te[ok], ts=ds.ts[te][ok],
                                                 y=y[te][ok], pred=p[ok, 0])))
                # importancia espectral (solo by_day)
                if keep:
                    e = ex["patch"]
                    Zte = e["scaler_x"].transform(X[te]).astype(np.float32)
                    fn = lambda Z, e=e: e["scaler_y"].inverse(predict_nn(e["model"], Z, C.get_device()))
                    imp, base_rmse = interpret.block_importance(fn, Zte, y[te], n_rep=3)
                    imp_nn.append(imp)
                    pls = ex["pls"]["model"].models[0]
                    from .models import pls_vip
                    imp_vip.append(pls_vip(pls))

    # métricas agregadas (pooled OOF) por split/modelo
    oofdf = pd.concat(oof, ignore_index=True)
    oofdf.to_csv(C.MET / "turbidez_oof.csv", index=False)
    for sk in SPLITS:
        for m in REG_MODELS:
            d = oofdf[(oofdf.split == sk) & (oofdf.model == m)]
            reg_rows.append(dict(exp="turbidez", target="turbimax_turbidity_fnu", split=sk, fold="pooled", model=m,
                                 task="regresion", **regression_metrics(d.y.values, d.pred.values)))
            for tag, lo, hi in (("ext_50_150", LOW, HIGH), ("ext_fnu_conv", lo_fnu, hi_fnu)):
                lab = ext_labels(d.y.values, lo, hi)
                ok = np.isfinite(lab)
                cls_rows.append(dict(exp="turbidez", target="turbimax_turbidity_fnu", split=sk, fold="pooled", model=m,
                                     task=f"umbral_regresion_{tag}", n_test_ext=int(ok.sum()),
                                     **classification_metrics(lab[ok], d.pred.values[ok], thr=hi)))
        for m in CLS_MODELS:
            d = oofdf[(oofdf.split == sk) & (oofdf.model == m + "_directo")]
            cls_rows.append(dict(exp="turbidez", target="turbimax_turbidity_fnu", split=sk, fold="pooled", model=m,
                                 task="clasificador_directo", n_test_ext=len(d),
                                 **classification_metrics((d.y.values > HIGH).astype(int), d.pred.values, thr=0.5)))
    cfg = dict(models_reg=REG_MODELS, models_cls=CLS_MODELS, low=LOW, high=HIGH, low_fnu_conv=lo_fnu, high_fnu_conv=hi_fnu,
               splits=SPLITS, n=len(ds), days=len(set(day)), quick=quick)
    save_exp("turbidez_regresion", reg_rows, cfg)
    save_exp("turbidez_clasificacion", cls_rows, cfg)
    save_hist("turbidez", hists)
    tab = interpret.block_table(imp_nn)
    tab["vip_pls_mean"] = np.vstack(imp_vip).mean(0).reshape(-1, interpret.BLOCK).mean(1)
    tab.to_csv(C.MET / "importancia_turbidez.csv", index=False)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
