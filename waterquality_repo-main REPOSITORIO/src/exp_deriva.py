"""P19: efecto de la deriva temporal. Bloques temporales contiguos y validación hacia adelante."""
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

MODELS = ["dummy", "ridge", "pls", "rf", "single_token", "patch"]
LAB_TARGETS = ["lab_turbidity_ntu", "lab_doc_mg_l", "lab_nh4_mg_l", "lab_so4_mg_l"]


def run(name, ds, Y, targets, kinds, hp):
    rows, oof = [], []
    for sk in kinds:
        for f, (tr, te) in enumerate(make_splits(ds.day, sk, 5)):
            with Timer(f"deriva {name} {sk} fold {f} (tr={len(tr)}, te={len(te)}, {ds.ts[te].min().date()}..{ds.ts[te].max().date()})"):
                preds, _, _ = regression_fold(ds.X, Y, ds.day, tr, te, sk, MODELS, seed=C.SEED + f, hp=hp)
                for m, P in preds.items():
                    for j, t in enumerate(targets):
                        ok = np.isfinite(Y[te, j])
                        mt = regression_metrics(Y[te, j][ok], P[ok, j]) if ok.sum() >= 5 else dict(n=int(ok.sum()), r2=np.nan, rmse=np.nan, mae=np.nan)
                        rows.append(dict(exp=f"deriva_{name}", target=t, split=sk, fold=f, model=m,
                                         test_start=str(ds.ts[te].min().date()), test_end=str(ds.ts[te].max().date()), **mt))
                        oof.append(pd.DataFrame(dict(target=t, split=sk, fold=f, model=m, y=Y[te, j][ok], pred=P[ok, j])))
    o = pd.concat(oof)
    for (t, sk, m), d in o.groupby(["target", "split", "model"]):
        rows.append(dict(exp=f"deriva_{name}", target=t, split=sk, fold="pooled", model=m, **regression_metrics(d.y.values, d.pred.values)))
    return rows


def main(quick: bool = False):
    C.set_seed()
    hp = dict(max_epochs=8) if quick else {}
    tds = data.build_turbidity_dataset()
    rows = run("turbidez", tds, tds.Y, ["turbimax_turbidity_fnu"], ["blocks", "forward"], hp)
    lds = data.build_lab_dataset().select_targets(LAB_TARGETS)
    rows += run("lab", lds, lds.Y, LAB_TARGETS, ["blocks", "forward"], hp)
    save_exp("deriva_temporal", rows, dict(models=MODELS, kinds=["blocks", "forward"], quick=quick))


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
