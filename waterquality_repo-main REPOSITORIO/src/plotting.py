"""Estilo común de figuras (P02): backend Agg, PNG 150 dpi + PDF vectorial. Nunca plt.show()."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config as C  # noqa: E402

# Okabe-Ito (apta para daltonismo)
PAL = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00", purple="#CC79A7",
           sky="#56B4E9", yellow="#F0E442", black="#222222", grey="#8A8A8A")
MODEL_COLORS = {"dummy": PAL["grey"], "ridge": PAL["sky"], "pls": PAL["green"], "rf": PAL["orange"],
                "single_token": PAL["red"], "patch": PAL["blue"],
                "logreg": PAL["sky"]}
MODEL_LABELS = {"dummy": "Dummy", "ridge": "Ridge", "pls": "PLS", "rf": "Random Forest",
                "single_token": "Transformer 1 token", "patch": "Transformer Patch", "logreg": "Reg. logística"}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "figure.constrained_layout.use": True, "font.family": "DejaVu Sans",
})


def save(fig, name: str) -> None:
    """Guarda resultados/figuras/<name>.png (150 dpi) y .pdf."""
    C.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG / f"{name}.png", dpi=150)
    fig.savefig(C.FIG / f"{name}.pdf")
    plt.close(fig)
    print(f"[fig] {name}")
