"""Cuantifica la fuga temporal (P07): mismo modelo con split random vs by_day (Δ R², Δ AUC)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import config as C
from . import data
from .common import Timer, save_exp
from .metrics import classification_metrics, regression_metrics
from .splits import make_splits
from .training import regression_fold

MODELS = ["ridge", "pls", "rf", "single_token", "patch"]
TARGETS = ["lab_doc_mg_l", "lab_nh4_mg_l", "lab_so4_mg_l"]


def main(quick: bool = False):
    C.set_seed()
    ds = data.build_lab_dataset().select_targets(TARGETS)
    hp = dict(max_epochs=8) if quick else {}
    rows, oof = [], []
    for sk in ("random", "by_day"):
        for f, (tr, te) in enumerate(make_splits(ds.day, sk, 5)):
            with Timer(f"fuga {sk} fold {f}"):
                preds, _, _ = regression_fold(ds.X, ds.Y, ds.day, tr, te, sk, MODELS, seed=C.SEED + f, hp=hp)
                med = np.nanmedian(ds.Y[tr], axis=0)
                for m, P in preds.items():
                    for j, t in enumerate(TARGETS):
                        y = ds.Y[te, j]
                        lab = (y > med[j]).astype(int)
                        rows.append(dict(exp="fuga", target=t, split=sk, fold=f, model=m,
                                         **regression_metrics(y, P[:, j]),
                                         **{k: v for k, v in classification_metrics(lab, P[:, j], thr=med[j]).items() if k in ("auc", "f1")}))
                        oof.append(pd.DataFrame(dict(target=t, split=sk, fold=f, model=m, y=y, pred=P[:, j], lab=lab)))
    o = pd.concat(oof, ignore_index=True)
    for (t, sk, m), d in o.groupby(["target", "split", "model"]):
        rows.append(dict(exp="fuga", target=t, split=sk, fold="pooled", model=m, **regression_metrics(d.y.values, d.pred.values),
                         auc=classification_metrics(d.lab.values, d.pred.values)["auc"]))
    # turbidez del sensor: se reutilizan los resultados de exp_turbidez (mismos splits y modelos)
    tr_ = pd.read_csv(C.MET / "turbidez_regresion.csv")
    tc_ = pd.read_csv(C.MET / "turbidez_clasificacion.csv")
    tr_ = tr_[tr_.model.isin(MODELS)]
    tc_ = tc_[(tc_.task == "umbral_regresion_ext_50_150") & tc_.model.isin(MODELS)][["split", "fold", "model", "auc", "f1"]]
    t = tr_.merge(tc_, on=["split", "fold", "model"], how="left")
    t["target"] = "turbimax_turbidity_fnu"
    t["exp"] = "fuga"
    out = pd.concat([pd.DataFrame(rows), t[[c for c in t.columns if c != "task"]]], ignore_index=True)
    cfg = dict(models=MODELS, targets=TARGETS + ["turbimax_turbidity_fnu (de exp_turbidez)"], quick=quick,
               auc_def="lab: positivo = y_test > mediana(y_train); turbidez: extremos 50/150 FNU")
    save_exp("fuga_temporal", out.to_dict("records"), cfg)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
