"""Utilidades compartidas por los experimentos."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def save_exp(name: str, rows: list[dict], config: dict) -> pd.DataFrame:
    """resultados/metricas/<name>.csv (una fila por objetivo×modelo×split×fold) + <name>.json (config)."""
    df = pd.DataFrame(rows)
    df.to_csv(C.MET / f"{name}.csv", index=False)
    cfg = dict(config, seed=C.SEED, hparams=C.HPARAMS, n_rows_metrics=len(df),
               fecha=time.strftime("%Y-%m-%d %H:%M:%S"))
    (C.MET / f"{name}.json").write_text(json.dumps(cfg, indent=2, default=str, ensure_ascii=False))
    print(f"[exp] {name}: {len(df)} filas de métricas")
    return df


def save_hist(name: str, hists: dict) -> None:
    (C.MET / f"{name}_hist.json").write_text(json.dumps(hists, default=float))


def pooled_regression_rows(base: dict, y, pred_by_model: dict, extra: dict | None = None):
    from .metrics import regression_metrics
    rows = []
    for m, p in pred_by_model.items():
        rows.append({**base, "model": m, "fold": "pooled", **regression_metrics(y, p), **(extra or {})})
    return rows


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        print(f"[time] {self.label}: {time.time() - self.t:.1f}s", flush=True)
