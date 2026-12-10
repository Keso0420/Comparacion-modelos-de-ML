"""Rutas absolutas, semillas y dispositivo. Una sola copia de cada CSV (la de la raíz)."""
from __future__ import annotations

import os
import random
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", message=".*highly fragmented.*")

ROOT = Path(__file__).resolve().parents[1]

# --- datos (P03: una sola copia; turbidez desde turbidez/) ---
SPECTRA_CSV = ROOT / "flume_mvx_reflectance.csv"
LAB_CSV = ROOT / "laboratory_measurements.csv"
ORGANIC_CSV = ROOT / "laboratory_measurements_organic_chemicals.csv"
TURBIDITY_CSV = ROOT / "turbidez" / "flume_turbimax_turbidity.csv"

# --- salidas ---
RES = ROOT / "resultados"
FIG = RES / "figuras"
MET = RES / "metricas"
TAB = RES / "tablas"
LOG = RES / "logs"
BASE_RES = RES / "baseline"
for _d in (FIG, MET, TAB, LOG, BASE_RES):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42

MG_L_TARGETS = [
    "lab_turbidity_ntu", "lab_tss_mg_l", "lab_doc_mg_l", "lab_toc_mg_l", "lab_nsol_mg_l",
    "lab_ntot_mg_l", "lab_nh4_mg_l", "lab_po4_mg_l", "lab_so4_mg_l",
]
NG_L_TARGETS = [
    "lab_acesulfame_ng_l", "lab_caffeine_ng_l", "lab_cyclamate_ng_l", "lab_candesartan_ng_l",
    "lab_citalopram_ng_l", "lab_diclofenac_ng_l", "lab_hydrochlorthiazide_ng_l",
    "lab_triclosan_ng_l", "lab_13-diphenylguanidine_ng_l", "lab_6ppd-quinone_ng_l",
    "lab_hmmm_ng_l", "lab_24-d_ng_l", "lab_carbendazim_ng_l", "lab_diuron_ng_l",
    "lab_mcpa_ng_l", "lab_mecoprop_ng_l", "lab_oit_ng_l", "lab_4-&5-methylbenzotriazole_ng_l",
    "lab_benzotriazole_ng_l", "lab_deet_ng_l",
]

# hiperparámetros por defecto (PLAN §3.2)
HPARAMS = dict(d_model=64, nhead=4, num_layers=2, patch=10, dropout=0.1, lr=5e-4,
               weight_decay=1e-4, batch_size=32, max_epochs=300, patience=20)

# criterios de evaluabilidad (P18)
MIN_REAL_VALUES = 30
MIN_POS_NEG = 8


def short(name: str) -> str:
    """lab_doc_mg_l -> doc ; lab_4-&5-methylbenzotriazole_ng_l -> 4-&5-methylbenzotriazole."""
    n = name.removeprefix("lab_")
    for suf in ("_mg_l", "_ng_l", "_ntu"):
        n = n.removesuffix(suf)
    return n


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    """P13: semillas en random, numpy y torch (incl. CUDA)."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
