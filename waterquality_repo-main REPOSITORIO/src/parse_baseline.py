"""Parsea los logs de baseline/<script>/log_run*.txt a resultados/baseline/<script>.csv (formato largo)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C

B = C.ROOT / "baseline"
NUM = r"(-?\d+\.\d+|nan)"


def f(x):
    return np.nan if x == "nan" else float(x)


def parse_regresion(txt, run):
    rows, sec = [], None
    for ln in txt.splitlines():
        if "Métricas de Regresión" in ln:
            sec = "regresion"
        elif "Métricas de Clasificación" in ln:
            sec = "clasificacion"
        m = re.match(rf"(lab_\S+): R²={NUM}, MSE={NUM}, RMSE={NUM}, MAE={NUM}", ln)
        if m and sec == "regresion":
            for k, v in zip(("r2", "mse", "rmse", "mae"), m.groups()[1:]):
                rows.append(dict(run=run, task="regresion", target=m.group(1), metric=k, value=f(v)))
        m = re.match(rf"(lab_\S+): Accuracy={NUM}, F1={NUM}, AUC={NUM}", ln)
        if m and sec == "clasificacion":
            for k, v in zip(("acc", "f1_weighted", "auc"), m.groups()[1:]):
                rows.append(dict(run=run, task="clasificacion_percentil", target=m.group(1), metric=k, value=f(v)))
    return rows


def parse_clasification(txt, run):
    rows = []
    for m in re.finditer(rf"--- (lab_\S+) ---\s*\nF1-score: {NUM}, AUC: {NUM}", txt):
        rows.append(dict(run=run, task="clasificacion_mediana", target=m.group(1), metric="f1", value=f(m.group(2))))
        rows.append(dict(run=run, task="clasificacion_mediana", target=m.group(1), metric="auc", value=f(m.group(3))))
    return rows


def parse_clasification2(txt, run):
    rows, sec = [], None
    for ln in txt.splitlines():
        if "DETECCIÓN" in ln:
            sec = "deteccion"
        elif "CLASIFICACIÓN (baja/alta)" in ln:
            sec = "nivel"
        m = re.match(rf"(lab_\S+): F1={NUM}, AUC={NUM}", ln)
        if m and sec:
            rows.append(dict(run=run, task=sec, target=m.group(1), metric="f1", value=f(m.group(2))))
            rows.append(dict(run=run, task=sec, target=m.group(1), metric="auc", value=f(m.group(3))))
            n = re.search(r"N_pos_test=(\d+)", ln)
            if n:
                rows.append(dict(run=run, task=sec, target=m.group(1), metric="n_pos_test", value=float(n.group(1))))
    return rows


def parse_turbidez(txt, run):
    rows = []
    pats = {"mse": rf"MSE\s*: {NUM}", "rmse": rf"RMSE: {NUM}", "mae": rf"MAE\s*: {NUM}", "r2": rf"R²\s*: {NUM}",
            "f1": rf"F1-Score(?: \(método paper\))?: {NUM}", "auc": rf"AUC(?: \(método paper\))?: {NUM}"}
    for k, p in pats.items():
        m = re.search(p, txt)
        if m:
            rows.append(dict(run=run, task="turbidez", target="turbimax_turbidity_fnu", metric=k, value=f(m.group(1))))
    m = re.search(rf"MSE\) en el conjunto de prueba: {NUM}|MSE en conjunto de prueba: {NUM}", txt)
    if m and not any(r["metric"] == "mse" for r in rows):
        rows.append(dict(run=run, task="turbidez", target="turbimax_turbidity_fnu", metric="mse", value=f(m.group(1) or m.group(2))))
    return rows


PARSERS = {"regresion": parse_regresion, "clasification": parse_clasification, "clasification2": parse_clasification2,
           "v1_final": parse_turbidez, "v2_final": parse_turbidez}


def main():
    for name, fn in PARSERS.items():
        rows = []
        for p in sorted((B / name).glob("log_run*.txt")):
            run = int(re.search(r"run(\d+)", p.name).group(1))
            rows += fn(p.read_text(errors="replace"), run)
        for r in rows:
            r["script"] = name
        df = pd.DataFrame(rows)
        df.to_csv(C.BASE_RES / f"{name}.csv", index=False)
        print(name, len(df), "filas; corridas:", sorted(df.run.unique()) if len(df) else [])
    # tiempos y códigos de retorno
    t = []
    for d in sorted(B.iterdir()):
        tf = d / "tiempos.txt"
        if tf.exists():
            for ln in tf.read_text().splitlines():
                m = re.match(r"run(\d+) rc=(\d+) segundos=([\d.]+)", ln)
                if m:
                    t.append(dict(script=d.name, run=int(m.group(1)), rc=int(m.group(2)), segundos=float(m.group(3))))
    pd.DataFrame(t).to_csv(C.BASE_RES / "tiempos.csv", index=False)


if __name__ == "__main__":
    main()
