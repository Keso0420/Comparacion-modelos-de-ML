#!/usr/bin/env python3
"""
run_v2_trainer.py - Entrena SVM + XGBoost sobre los datasets de ml_dataset_generator_v2.py
con su clase OptimizedModelTrainer y guarda una tabla CSV de resultados.

Este es el unico pipeline del repositorio con split TEMPORAL (train < val < test), por eso sirve de
contraste frente al pipeline "spectral enhanced" (split aleatorio).

Ejecutar desde la raiz:
    .venv/bin/python scripts/run_v2_trainer.py --data_dir ultra_strict_datasets
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml_dataset_generator_v2 import OptimizedModelTrainer, list_available_datasets  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="ultra_strict_datasets")
    ap.add_argument("--salida", default="resultados/tablas/v2_resultados.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    disponibles = list_available_datasets(args.data_dir)
    nombres = disponibles.get("ml", []) if isinstance(disponibles, dict) else []
    if not nombres:
        print("No hay datasets ML en", args.data_dir)
        return 1

    trainer = OptimizedModelTrainer(data_dir=args.data_dir)
    filas = []
    for nombre in sorted(nombres):
        res = trainer.train_single_contaminant(nombre, algorithms=["svm", "xgboost"])
        for algoritmo, r in res.items():
            fila = dict(r)
            # AUC en test (no lo calcula OptimizedModelTrainer): se obtiene del modelo guardado en memoria
            try:
                from ml_dataset_generator_v2 import load_optimized_dataset
                ds = load_optimized_dataset(nombre, "ml", args.data_dir)
                modelo = trainer.models[f"{nombre}_{algoritmo}"]
                y_test = np.asarray(ds["y_test"])
                if len(np.unique(y_test)) == 2:
                    fila["test_auc"] = float(roc_auc_score(y_test, modelo.predict_proba(ds["X_test"])[:, 1]))
                else:
                    fila["test_auc"] = float("nan")
                fila["test_pos_rate"] = float(np.mean(y_test))
                fila["train_pos_rate"] = float(np.mean(ds["y_train"]))
            except Exception as exc:  # noqa: BLE001
                print(f"   aviso: no se pudo calcular AUC de {nombre}/{algoritmo}: {exc}")
            filas.append(fila)

    if not filas:
        print("Ningun modelo entrenado")
        return 1
    df = pd.DataFrame(filas)
    Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.salida, index=False)
    print(f"\nResultados guardados en {args.salida} ({len(df)} modelos)")
    print(df.groupby("algorithm")[["test_accuracy", "test_f1"]].mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
