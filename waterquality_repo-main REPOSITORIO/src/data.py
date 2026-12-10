"""Carga, limpieza y unión de datos (P03, P04, P05, P08, P09).

Convenciones:
  * NaN = "no hay valor numérico" (no medido, no muestreado o <LOQ). Nunca se rellena con 0.
  * Para los orgánicos cada celda tiene tres estados mutuamente excluyentes:
        medido        -> valor numérico
        <LOQ          -> censurado (muestreado pero bajo el límite de cuantificación)
        no muestreado -> el timestamp no aparece en el CSV de orgánicos
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C

BAND_PREFIX = "mvx_reflectance"


def band_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith(BAND_PREFIX)]
    assert len(cols) == 200, f"se esperaban 200 bandas, hay {len(cols)}"
    return cols


WAVELENGTHS = np.arange(400, 800, 2)  # 400, 402, ..., 798 nm


# ----------------------------------------------------------------------------
# Cargadores individuales
# ----------------------------------------------------------------------------
def load_spectra_raw() -> pd.DataFrame:
    """Espectros tal cual (incluye inválidos), con timestamp parseado y ordenado."""
    df = pd.read_csv(C.SPECTRA_CSV)
    df = df.assign(ts=pd.to_datetime(df["timestamp_iso"]))
    df = df.sort_values("ts").reset_index(drop=True)
    assert len(df) == 5799, len(df)
    assert df["ts"].is_unique
    return df


def load_spectra() -> pd.DataFrame:
    """P08: solo filas con valid_data == 1 y sin NaN en las 200 bandas, ordenadas por tiempo."""
    df = load_spectra_raw()
    bands = band_columns(df)
    n0 = len(df)
    df = df[df["valid_data"] == 1]
    n_valid = len(df)
    df = df.dropna(subset=bands)
    assert n_valid == 5544, n_valid
    assert len(df) == 5544  # la única fila con NaN ya era valid_data == 0
    df = df.reset_index(drop=True)
    df.attrs["n_raw"] = n0
    return df


def load_lab() -> pd.DataFrame:
    """P09: deduplica timestamps repetidos (media por objetivo) y guarda n_replicas / métodos."""
    df = pd.read_csv(C.LAB_CSV)
    df["ts"] = pd.to_datetime(df["timestamp_iso"])
    assert len(df) == 529
    assert df.ts.duplicated().sum() == 4
    assert df["sampling_method"].value_counts().to_dict() == {"M": 426, "AS": 56, "AC": 47}
    agg = {c: "mean" for c in C.MG_L_TARGETS}
    g = df.groupby("ts")
    out = g.agg(agg)
    out["n_replicas"] = g.size()
    out["metodos"] = g["sampling_method"].agg(lambda s: "+".join(sorted(set(s))))
    out = out.reset_index().sort_values("ts").reset_index(drop=True)
    assert len(out) == 525
    return out


@dataclass
class Organic:
    """P05: tres estados por celda."""
    ts: pd.DatetimeIndex
    values: pd.DataFrame      # float, NaN donde <LOQ
    measured: pd.DataFrame    # bool: numérico
    loq: pd.DataFrame         # bool: "<LOQ"
    names: list[str] = field(default_factory=list)


def load_organic() -> Organic:
    df = pd.read_csv(C.ORGANIC_CSV, dtype=str)
    df["ts"] = pd.to_datetime(df["timestamp_iso"])
    df = df.sort_values("ts").reset_index(drop=True)
    assert len(df) == 86
    vals = df[C.NG_L_TARGETS].apply(lambda s: s.str.strip())
    loq = vals.eq("<LOQ")
    num = vals.where(~loq).apply(pd.to_numeric, errors="coerce")
    measured = num.notna()
    # todo valor no numérico debe ser exactamente "<LOQ"
    assert (loq | measured).all().all(), "hay celdas orgánicas ni numéricas ni <LOQ"
    assert int(loq["lab_24-d_ng_l"].sum()) == 76 and int(loq["lab_mcpa_ng_l"].sum()) == 69
    return Organic(ts=pd.DatetimeIndex(df["ts"]), values=num, measured=measured, loq=loq,
                   names=list(C.NG_L_TARGETS))


def load_turbidity() -> pd.DataFrame:
    df = pd.read_csv(C.TURBIDITY_CSV)
    df["ts"] = pd.to_datetime(df["timestamp_iso"])
    assert len(df) == 122648
    return df


# ----------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------
@dataclass
class Dataset:
    """Espectros X (n,200) + objetivos Y (n,k).

    Y tiene NaN donde NO hay valor numérico utilizable (no medido, no muestreado o <LOQ).
    `sampled[i,j]` indica que la fila i fue muestreada para el objetivo j (para orgánicos:
    el timestamp existe en el CSV); `loq[i,j]` marca <LOQ. Para variables sin censura,
    sampled == notna(Y) y loq == False.
    """
    X: np.ndarray
    ts: pd.DatetimeIndex
    day: np.ndarray            # str 'YYYY-MM-DD' (grupo para los splits por día)
    Y: np.ndarray
    targets: list[str]
    sampled: np.ndarray
    loq: np.ndarray
    meta: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __len__(self):
        return self.X.shape[0]

    def subset(self, idx) -> "Dataset":
        idx = np.asarray(idx)
        return Dataset(self.X[idx], self.ts[idx], self.day[idx], self.Y[idx], self.targets,
                       self.sampled[idx], self.loq[idx], self.meta.iloc[idx].reset_index(drop=True))

    def select_targets(self, names: list[str]) -> "Dataset":
        j = [self.targets.index(n) for n in names]
        return Dataset(self.X, self.ts, self.day, self.Y[:, j], list(names), self.sampled[:, j],
                       self.loq[:, j], self.meta)

    def n_real(self) -> dict[str, int]:
        return {t: int(np.isfinite(self.Y[:, j]).sum()) for j, t in enumerate(self.targets)}


def _day(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(ts).strftime("%Y-%m-%d"))


def build_lab_dataset() -> Dataset:
    """Espectros válidos ⋈ laboratorio (mg/L) ⋈ orgánicos, sin fillna (P04).

    Se reproduce la lógica original (outer lab+orgánicos, luego inner con espectros por
    timestamp exacto) pero con laboratorio deduplicado y espectros filtrados.
    """
    spec = load_spectra()
    lab = load_lab()
    org = load_organic()
    bands = band_columns(spec)

    org_df = org.values.copy()
    org_df.insert(0, "ts", org.ts)
    for c in C.NG_L_TARGETS:
        org_df["loq__" + c] = org.loq[c].to_numpy()
    org_df["org_sampled"] = True

    lab_org = pd.merge(lab, org_df, on="ts", how="outer")
    lab_org["org_sampled"] = lab_org["org_sampled"].fillna(False).astype(bool)
    for c in C.NG_L_TARGETS:
        lab_org["loq__" + c] = lab_org["loq__" + c].fillna(False).astype(bool)

    m = pd.merge(spec[["ts"] + bands], lab_org, on="ts", how="inner").sort_values("ts").reset_index(drop=True)

    targets = list(C.MG_L_TARGETS) + list(C.NG_L_TARGETS)
    Y = m[targets].to_numpy(dtype=float)
    sampled = np.zeros_like(Y, dtype=bool)
    loq = np.zeros_like(Y, dtype=bool)
    for j, t in enumerate(targets):
        if t in C.NG_L_TARGETS:
            sampled[:, j] = m["org_sampled"].to_numpy()
            loq[:, j] = m["loq__" + t].to_numpy()
        else:
            sampled[:, j] = np.isfinite(Y[:, j])
    meta = m[["ts", "n_replicas", "metodos", "org_sampled"]].copy()
    meta["n_replicas"] = meta["n_replicas"].fillna(0).astype(int)
    meta["metodos"] = meta["metodos"].fillna("")
    ds = Dataset(X=m[bands].to_numpy(dtype=np.float32), ts=pd.DatetimeIndex(m["ts"]),
                 day=_day(m["ts"]), Y=Y, targets=targets, sampled=sampled, loq=loq, meta=meta)
    _check_lab(ds)
    return ds


def _check_lab(ds: Dataset) -> None:
    n = len(ds)
    n_org = int(ds.meta["org_sampled"].sum())
    nr = ds.n_real()
    print(f"[data] lab dataset: n={n}, con orgánicos={n_org}, días={len(set(ds.day))}")
    print("[data] n_real mg/L:", {C.short(k): nr[k] for k in C.MG_L_TARGETS})
    # valores observados (plan §1, ajustados a los filtros; ver bitácora)
    assert n == 467, n
    assert n_org == 84, n_org
    assert not np.isnan(ds.X).any()
    for j, t in enumerate(ds.targets):
        assert not (ds.loq[:, j] & np.isfinite(ds.Y[:, j])).any()   # <LOQ y numérico son excluyentes


def build_turbidity_dataset() -> Dataset:
    """Espectros válidos ⋈ turbidez válida del sensor (FNU)."""
    spec = load_spectra()
    tur = load_turbidity()
    bands = band_columns(spec)
    tv = tur[tur["valid_data"] == 1][["ts", "turbimax_turbidity_fnu"]]
    assert len(tv) == 89865, len(tv)
    m = pd.merge(spec[["ts"] + bands], tv, on="ts", how="inner").sort_values("ts").reset_index(drop=True)
    y = m["turbimax_turbidity_fnu"].to_numpy(dtype=float)[:, None]
    ds = Dataset(X=m[bands].to_numpy(dtype=np.float32), ts=pd.DatetimeIndex(m["ts"]), day=_day(m["ts"]),
                 Y=y, targets=["turbimax_turbidity_fnu"], sampled=np.isfinite(y), loq=np.zeros_like(y, bool),
                 meta=m[["ts"]].copy())
    assert len(ds) == 4645, len(ds)
    print(f"[data] turbidez dataset: n={len(ds)}, días={len(set(ds.day))}, "
          f"<50={(y<50).sum()}, 50-150={((y>=50)&(y<=150)).sum()}, >150={(y>150).sum()}")
    return ds


def full_lab_table() -> pd.DataFrame:
    """Tabla (muestra x objetivo) útil para el EDA: unión outer espectro-lab para estudiar cobertura."""
    ds = build_lab_dataset()
    df = pd.DataFrame(ds.Y, columns=ds.targets)
    df.insert(0, "ts", ds.ts)
    return df
