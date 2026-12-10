"""Análisis exploratorio F01–F13 + tablas auxiliares (P14: regenera data_anaylisis de forma reproducible)."""
from __future__ import annotations

import json

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import acf

from . import config as C
from . import data
from .plotting import PAL, plt, save

rng = np.random.RandomState(C.SEED)
WL = data.WAVELENGTHS
ORG_DAYS = ["2023-06-21", "2023-10-14", "2023-10-20", "2023-10-24"]
STATS: dict = {}


def _mark_org_days(ax):
    for d in ORG_DAYS:
        ax.axvline(pd.Timestamp(d), color=PAL["red"], alpha=0.5, lw=1)


# ----------------------------------------------------------------------------
def f01_mean_spectra():
    raw = data.load_spectra_raw()
    bands = data.band_columns(raw)
    valid = raw[(raw.valid_data == 1)][bands].to_numpy()
    inval = raw[(raw.valid_data == 0)][bands].dropna().to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for A, lab, col in ((valid, f"válidos (n={len(valid)})", PAL["blue"]), (inval, f"inválidos (n={len(inval)})", PAL["red"])):
        mu, sd = A.mean(0), A.std(0)
        ax[0].plot(WL, mu, color=col, label=lab)
        ax[0].fill_between(WL, mu - sd, mu + sd, color=col, alpha=0.2)
        ax[1].plot(WL, sd / mu, color=col, label=lab)
    ax[0].set(xlabel="Longitud de onda (nm)", ylabel="Reflectancia", title="Espectro medio ± 1 desv. estándar")
    ax[1].set(xlabel="Longitud de onda (nm)", ylabel="Coef. de variación (σ/μ)", title="Variabilidad relativa por banda")
    ax[0].legend()
    save(fig, "F01_espectro_medio_validos_invalidos")
    STATS["F01"] = dict(n_valid=len(valid), n_invalid=len(inval), n_nan_spectrum=int(len(raw) - len(valid) - len(inval)),
                        refl_min=float(np.nanmin(raw[bands].to_numpy())), refl_max=float(np.nanmax(raw[bands].to_numpy())),
                        mean_valid_400=float(valid[:, 0].mean()), mean_valid_798=float(valid[:, -1].mean()),
                        mean_invalid_600=float(inval[:, 100].mean()), mean_valid_600=float(valid[:, 100].mean()),
                        cv_valid_mean=float((valid.std(0) / valid.mean(0)).mean()),
                        cv_invalid_mean=float((inval.std(0) / inval.mean(0)).mean()))


def f02_spectra_by_turbidity(tds):
    idx = rng.choice(len(tds), 300, replace=False)
    t = tds.Y[idx, 0]
    order = np.argsort(t)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    norm = LogNorm(vmin=max(t.min(), 1), vmax=t.max())
    cmap = plt.get_cmap("viridis")
    for i in order:
        ax.plot(WL, tds.X[idx[i]], color=cmap(norm(max(t[i], 1))), lw=0.6, alpha=0.8)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, label="Turbidez del sensor (FNU, escala log)")
    ax.set(xlabel="Longitud de onda (nm)", ylabel="Reflectancia", title="300 espectros al azar coloreados por turbidez")
    save(fig, "F02_espectros_por_turbidez")
    lo, hi = t < np.percentile(t, 20), t > np.percentile(t, 80)
    X = tds.X[idx]
    STATS["F02"] = dict(corr_band600_logturb=float(stats.spearmanr(X[:, 100], t)[0]),
                        corr_band750_logturb=float(stats.spearmanr(X[:, 175], t)[0]),
                        corr_band450_logturb=float(stats.spearmanr(X[:, 25], t)[0]),
                        ratio_mean_refl_high_vs_low=float(X[hi].mean() / X[lo].mean()))


def f03_timeseries(tds):
    tur = data.load_turbidity()
    tv = tur[tur.valid_data == 1].set_index("ts")["turbimax_turbidity_fnu"]
    spec = data.load_spectra()
    lab = data.load_lab()
    fig, ax = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    ax[0].plot(tv.resample("30min").mean().index, tv.resample("30min").mean().values, lw=0.5, color=PAL["blue"])
    ax[0].set(ylabel="Turb. sensor (FNU)", title="Series de tiempo (líneas rojas: 4 días de muestreo de orgánicos)")
    ax[1].scatter(lab.ts, lab.lab_turbidity_ntu, s=6, color=PAL["orange"])
    ax[1].set(ylabel="Turb. laboratorio (NTU)")
    for k, nm in enumerate((450, 600, 750)):
        col = f"mvx_reflectance{nm}_"
        ax[2 + k].plot(spec.ts, spec[col], lw=0.4, color=PAL["green"])
        ax[2 + k].set(ylabel=f"Refl. {nm} nm")
    for a in ax:
        _mark_org_days(a)
    ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    save(fig, "F03_series_de_tiempo")
    STATS["F03"] = dict(first=str(spec.ts.min()), last=str(spec.ts.max()), n_days_spectra=int(spec.ts.dt.date.nunique()),
                        median_step_min=float(spec.ts.diff().dt.total_seconds().median() / 60),
                        frac_step_30=float((spec.ts.diff().dt.total_seconds() == 1800).mean()),
                        frac_step_60=float((spec.ts.diff().dt.total_seconds() == 3600).mean()))


def f04_coverage(ds):
    state = np.zeros(ds.Y.shape, dtype=int)         # 0 no muestreado/no medido, 1 medido, 2 <LOQ
    state[np.isfinite(ds.Y)] = 1
    state[ds.loq] = 2
    cmap = ListedColormap(["#E8E8E8", PAL["blue"], PAL["orange"]])
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.imshow(state, aspect="auto", cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3), interpolation="nearest")
    ax.set_xticks(range(len(ds.targets)))
    ax.set_xticklabels([C.short(t) for t in ds.targets], rotation=75, ha="right")
    ax.axvline(8.5, color="k", lw=1)
    yt = [int(np.where(ds.day == d)[0][0]) for d in ORG_DAYS if (ds.day == d).any()]
    ax.set_yticks(yt)
    ax.set_yticklabels([ds.day[i] for i in yt])
    ax.set(ylabel="Muestras ordenadas por tiempo (467)")
    fig.suptitle("Matriz de cobertura: qué objetivo existe en cada muestra")
    ax.grid(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#E8E8E8", label="no medido / no muestreado"), Patch(color=PAL["blue"], label="valor numérico"),
                       Patch(color=PAL["orange"], label="<LOQ")], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "F04_matriz_cobertura")
    cov = pd.DataFrame({"target": ds.targets, "n_numeric": np.isfinite(ds.Y).sum(0), "n_loq": ds.loq.sum(0),
                        "n_not_sampled": (state == 0).sum(0), "n_rows": len(ds)})
    cov["pct_numeric"] = 100 * cov.n_numeric / cov.n_rows
    cov.to_csv(C.MET / "eda_cobertura_targets.csv", index=False)


def _corr_table(df, method):
    cols = list(df.columns)
    r = pd.DataFrame(index=cols, columns=cols, dtype=float)
    p = r.copy()
    n = r.copy()
    for a in cols:
        for b in cols:
            ok = df[a].notna() & df[b].notna()
            n.loc[a, b] = ok.sum()
            if ok.sum() > 3:
                f = stats.spearmanr if method == "spearman" else stats.pearsonr
                rr, pp = f(df.loc[ok, a], df.loc[ok, b])
                r.loc[a, b], p.loc[a, b] = rr, pp
    return r, p, n


def _heat(ax, r, p, n, title):
    names = [C.short(c) for c in r.columns]
    im = ax.imshow(r.values.astype(float), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            v, pv = r.values[i, j], p.values[i, j]
            if np.isfinite(v):
                star = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
                ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 else "black")
    ax.grid(False)
    ax.set_title(title)
    return im


def f05_correlations():
    lab = data.load_lab()[C.MG_L_TARGETS]
    for method, name in (("spearman", "F05_correlacion_lab_spearman"), ("pearson", "F05b_correlacion_lab_pearson")):
        r, p, n = _corr_table(lab, method)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = _heat(ax, r, p, n, f"Correlación de {method.capitalize()} entre objetivos de laboratorio\n(* p<0,05  ** p<0,01  *** p<0,001; pares completos)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        save(fig, name)
        r.to_csv(C.MET / f"eda_corr_lab_{method}.csv")
        n.to_csv(C.MET / f"eda_corr_lab_{method}_n.csv")


def f06_band_correlation(ds):
    Xr = np.apply_along_axis(stats.rankdata, 0, ds.X)
    rows = {}
    for j, t in enumerate(ds.targets):
        ok = np.isfinite(ds.Y[:, j])
        if ok.sum() < 8:
            continue
        yr = stats.rankdata(ds.Y[ok, j])
        xr = np.apply_along_axis(stats.rankdata, 0, ds.X[ok])
        xc, yc = xr - xr.mean(0), yr - yr.mean()
        rows[t] = (xc * yc[:, None]).sum(0) / np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum())
    res = pd.DataFrame(rows, index=WL)
    res.to_csv(C.MET / "eda_spearman_banda_objetivo.csv", index_label="wavelength_nm")
    n_real = ds.n_real()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cm = plt.get_cmap("tab10")
    for i, t in enumerate(C.MG_L_TARGETS):
        if t in res:
            ax[0].plot(WL, res[t], color=cm(i), label=f"{C.short(t)} (n={n_real[t]})")
    org_ok = [t for t in C.NG_L_TARGETS if t in res and n_real[t] >= C.MIN_REAL_VALUES]
    cm2 = plt.get_cmap("tab20")
    for i, t in enumerate(org_ok):
        ax[1].plot(WL, res[t], color=cm2(i), label=f"{C.short(t)} (n={n_real[t]})")
    for a, ttl in zip(ax, ("9 objetivos mg/L", "Orgánicos con n ≥ 30 valores numéricos")):
        a.axhline(0, color="k", lw=0.6)
        a.set(xlabel="Longitud de onda (nm)", title=ttl)
        a.legend(fontsize=6, ncol=2)
    ax[0].set_ylabel("Correlación de Spearman con la banda")
    save(fig, "F06_espectro_de_correlacion")
    STATS["F06"] = {t: dict(max_abs=float(res[t].abs().max()), wl_at_max=int(WL[res[t].abs().values.argmax()]),
                            mean_400_500=float(res[t][(WL >= 400) & (WL <= 500)].mean()),
                            mean_600_798=float(res[t][(WL >= 600)].mean())) for t in res.columns}


def f07_ntu_fnu():
    lab = data.load_lab()[["ts", "lab_turbidity_ntu"]].dropna().sort_values("ts")
    tur = data.load_turbidity()
    tv = tur[tur.valid_data == 1][["ts", "turbimax_turbidity_fnu"]].sort_values("ts")
    m = pd.merge_asof(lab, tv, on="ts", direction="nearest", tolerance=pd.Timedelta("2min")).dropna()
    x, y = m.lab_turbidity_ntu.values, m.turbimax_turbidity_fnu.values
    sl, ic, r, p, se = stats.linregress(x, y)
    slope0 = float((x * y).sum() / (x * x).sum())
    rho = float(stats.spearmanr(x, y)[0])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].scatter(x, y, s=10, alpha=0.6, color=PAL["blue"])
    xx = np.linspace(0, x.max() * 1.05, 50)
    ax[0].plot(xx, xx, "--", color=PAL["grey"], label="1:1")
    ax[0].plot(xx, ic + sl * xx, color=PAL["red"], label=f"MCO: y={sl:.2f}x{ic:+.1f}  (R²={r**2:.2f})")
    ax[0].set(xlabel="Turbidez laboratorio (NTU)", ylabel="Turbidez sensor (FNU)", title=f"n={len(m)} pares (±2 min), ρ={rho:.2f}")
    ax[0].legend()
    ratio = y / x
    ax[1].hist(ratio[np.isfinite(ratio) & (ratio < 5)], bins=30, color=PAL["blue"], alpha=0.8)
    ax[1].axvline(1, color=PAL["grey"], ls="--")
    ax[1].axvline(np.median(ratio), color=PAL["red"], label=f"mediana FNU/NTU = {np.median(ratio):.2f}")
    ax[1].set(xlabel="FNU / NTU", ylabel="Frecuencia", title="Cociente sensor/laboratorio")
    ax[1].legend()
    save(fig, "F07_turbidez_ntu_vs_fnu")
    STATS["F07"] = dict(n_pairs=int(len(m)), slope=float(sl), intercept=float(ic), r2=float(r ** 2), slope_through_origin=slope0,
                        spearman=rho, median_ratio_fnu_ntu=float(np.median(ratio)),
                        thr50_ntu_in_fnu=float(ic + sl * 50), thr150_ntu_in_fnu=float(ic + sl * 150),
                        lab_min=float(x.min()), lab_max=float(x.max()))
    m.to_csv(C.MET / "eda_pares_ntu_fnu.csv", index=False)


def f08_distributions():
    lab = data.load_lab()
    org = data.load_organic()
    groups = {
        "mgl": (C.MG_L_TARGETS, lab[C.MG_L_TARGETS], (3, 3), (10, 8)),
        "org": (C.NG_L_TARGETS, org.values, (4, 5), (13, 9)),
    }
    summary = []
    for key, (names, df, shape, fs) in groups.items():
        for kind in ("hist_lineal", "hist_log10", "box_log10" if key == "org" else "box"):
            fig, axes = plt.subplots(*shape, figsize=fs)
            for a, t in zip(axes.ravel(), names):
                v = df[t].dropna().astype(float).values
                if len(v) == 0:
                    a.set_axis_off()
                    continue
                vv = np.log10(v[v > 0]) if "log10" in kind and len(v[v > 0]) else v
                if kind.startswith("hist"):
                    a.hist(vv, bins=20, color=PAL["blue"], alpha=0.85)
                else:
                    a.boxplot(vv, widths=0.5, patch_artist=True, boxprops=dict(facecolor=PAL["sky"]))
                a.set_title(f"{C.short(t)} (n={len(v)})", fontsize=8)
                a.tick_params(labelsize=7)
            for a in axes.ravel()[len(names):]:
                a.set_axis_off()
            save(fig, f"F08_{key}_{kind}")
        for t in names:
            v = df[t].dropna().astype(float)
            skew = float(stats.skew(v)) if len(v) > 2 else np.nan
            skl = float(stats.skew(np.log10(v[v > 0]))) if (v > 0).sum() > 2 else np.nan
            summary.append(dict(target=t, n=len(v), mean=v.mean(), median=v.median(), min=v.min(), max=v.max(),
                                skew=skew, skew_log10=skl))
    pd.DataFrame(summary).to_csv(C.MET / "eda_estadisticos_targets.csv", index=False)


def f09_loq_fraction(ds):
    names = C.NG_L_TARGETS
    nrow = len(ds)
    meas, loq, nos = [], [], []
    for t in names:
        j = ds.targets.index(t)
        meas.append(np.isfinite(ds.Y[:, j]).sum())
        loq.append(ds.loq[:, j].sum())
        nos.append(nrow - meas[-1] - loq[-1])
    meas, loq, nos = map(np.array, (meas, loq, nos))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(names))
    ax.bar(x, meas / nrow, color=PAL["blue"], label="medido (numérico)")
    ax.bar(x, loq / nrow, bottom=meas / nrow, color=PAL["orange"], label="<LOQ")
    ax.bar(x, nos / nrow, bottom=(meas + loq) / nrow, color="#D9D9D9", label="no muestreado")
    ax.set_xticks(x)
    ax.set_xticklabels([C.short(t) for t in names], rotation=70, ha="right")
    ax.set(ylabel="Fracción de las 467 muestras", title="Estados de cada celda de orgánicos")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.4))
    save(fig, "F09_estados_celda_organicos")
    n_org = int(ds.meta.org_sampled.sum())
    pd.DataFrame(dict(target=names, medido=meas, loq=loq, no_muestreado=nos, n_muestreadas=n_org,
                      frac_loq_entre_muestreadas=loq / n_org)).to_csv(C.MET / "eda_estados_organicos.csv", index=False)


def f10_pca(tds):
    spec = data.load_spectra()
    bands = data.band_columns(spec)
    X = StandardScaler().fit_transform(spec[bands].to_numpy())
    pca = PCA(n_components=10, random_state=C.SEED).fit(X)
    Z = pca.transform(X)
    tur = data.load_turbidity()
    tv = tur[tur.valid_data == 1][["ts", "turbimax_turbidity_fnu"]]
    d = pd.merge(pd.DataFrame({"ts": spec.ts, "pc1": Z[:, 0], "pc2": Z[:, 1]}), tv, on="ts", how="left")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    days = (spec.ts - spec.ts.min()).dt.total_seconds().values / 86400
    s1 = ax[0].scatter(Z[:, 0], Z[:, 1], c=days, s=4, cmap="turbo")
    fig.colorbar(s1, ax=ax[0], label="Días desde 2023-05-08")
    ax[0].set(xlabel="PC1", ylabel="PC2", title="Coloreado por fecha")
    ok = d.turbimax_turbidity_fnu.notna()
    s2 = ax[1].scatter(d.pc1[ok], d.pc2[ok], c=d.turbimax_turbidity_fnu[ok].clip(lower=1), s=4, cmap="viridis", norm=LogNorm())
    fig.colorbar(s2, ax=ax[1], label="Turbidez (FNU)")
    ax[1].set(xlabel="PC1", ylabel="PC2", title="Coloreado por turbidez")
    ev = pca.explained_variance_ratio_
    ax[2].bar(range(1, 11), ev * 100, color=PAL["blue"])
    ax[2].plot(range(1, 11), np.cumsum(ev) * 100, "o-", color=PAL["red"])
    ax[2].set(xlabel="Componente", ylabel="Varianza explicada (%)", title="Varianza explicada (barras) y acumulada")
    save(fig, "F10_pca_espectros")
    # deriva: eta² de PC1 respecto a la semana
    wk = spec.ts.dt.isocalendar().week.values
    g = pd.DataFrame({"pc1": Z[:, 0], "wk": wk})
    eta2 = float(1 - g.groupby("wk").pc1.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum() / ((g.pc1 - g.pc1.mean()) ** 2).sum())
    okc = d.turbimax_turbidity_fnu.notna()
    STATS["F10"] = dict(var_pc1=float(ev[0]), var_pc2=float(ev[1]), var_cum3=float(ev[:3].sum()), var_cum10=float(ev.sum()),
                        spearman_pc1_logturb=float(stats.spearmanr(d.pc1[okc], np.log(d.turbimax_turbidity_fnu[okc].clip(lower=1)))[0]),
                        eta2_pc1_semana=eta2, n_semanas=int(len(set(wk))))
    return pd.DataFrame({"ts": spec.ts, "pc1": Z[:, 0]})


def f11_acf(pc1_df):
    tur = data.load_turbidity()
    tv = tur[tur.valid_data == 1].set_index("ts")["turbimax_turbidity_fnu"].resample("30min").mean()
    nl = 48 * 7
    a_t = acf(tv.values, nlags=nl, missing="conservative", fft=False)
    p = pc1_df.set_index("ts")["pc1"].resample("30min").mean()
    a_p = acf(p.values, nlags=nl, missing="conservative", fft=False)
    lag_h = np.arange(nl + 1) / 2
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(lag_h, a_t, color=PAL["blue"], label="Turbidez del sensor")
    ax.plot(lag_h, a_p, color=PAL["orange"], label="PC1 del espectro")
    ax.axhline(0.5, color=PAL["grey"], ls="--", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="Retardo (horas)", ylabel="Autocorrelación", title="ACF (malla de 30 min, huecos ignorados)")
    ax.legend()
    save(fig, "F11_autocorrelacion")

    def first_below(a, thr):
        i = np.where(a < thr)[0]
        return float(lag_h[i[0]]) if len(i) else float("nan")
    STATS["F11"] = dict(turb_lag_h_below_0_5=first_below(a_t, 0.5), turb_lag_h_below_0_2=first_below(a_t, 0.2),
                        pc1_lag_h_below_0_5=first_below(a_p, 0.5), pc1_lag_h_below_0_2=first_below(a_p, 0.2),
                        turb_acf_1h=float(a_t[2]), turb_acf_6h=float(a_t[12]), turb_acf_24h=float(a_t[48]),
                        pc1_acf_1h=float(a_p[2]), pc1_acf_6h=float(a_p[12]), pc1_acf_24h=float(a_p[48]))


def f12_class_balance(ds):
    """Fracción de clase 'alta' (> mediana): original (con ceros artificiales) vs corregido (solo valores reales)."""
    rows = []
    for j, t in enumerate(ds.targets):
        y = ds.Y[:, j]
        y0 = np.nan_to_num(y, nan=0.0)                    # lógica original: fillna(0) (y <LOQ -> NaN -> 0)
        med0 = np.median(y0)
        hi0 = float((y0 > med0).mean())
        ok = np.isfinite(y)
        med1 = np.median(y[ok]) if ok.sum() else np.nan
        hi1 = float((y[ok] > med1).mean()) if ok.sum() else np.nan
        rows.append(dict(target=t, n_original=len(y), median_original=med0, frac_high_original=hi0,
                         n_real=int(ok.sum()), median_real=med1, frac_high_real=hi1,
                         frac_zero_artificial=float((~ok).mean())))
    df = pd.DataFrame(rows)
    df.to_csv(C.MET / "eda_balance_clases.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df.frac_high_original, 0.4, color=PAL["red"], label="original (fillna(0), n=467)")
    ax.bar(x + 0.2, df.frac_high_real, 0.4, color=PAL["blue"], label="corregido (solo valores reales)")
    ax.axhline(0.5, color=PAL["grey"], ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([C.short(t) for t in df.target], rotation=75, ha="right")
    ax.set(ylabel="Fracción de clase 'alta' (> mediana)", title="Balance de clases con la mediana de todos los datos", ylim=(0, 1))
    ax.legend()
    save(fig, "F12_balance_de_clases")
    # comparación con los CSV originales de data_anaylisis
    for nm in ("conventional", "organic"):
        orig = pd.read_csv(C.ROOT / "data_anaylisis" / f"class_balance_{nm}.csv")
        orig.to_csv(C.MET / f"eda_balance_clases_original_{nm}.csv", index=False)


def f13_band_corr(tds):
    spec = data.load_spectra()
    X = spec[data.band_columns(spec)].to_numpy()
    R = np.corrcoef(X.T)
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1, extent=[400, 798, 798, 400])
    fig.colorbar(im, ax=ax, label="Pearson")
    ax.set(xlabel="Longitud de onda (nm)", ylabel="Longitud de onda (nm)", title="Correlación entre bandas (200 × 200)")
    ax.grid(False)
    save(fig, "F13_correlacion_entre_bandas")
    iu = np.triu_indices(200, k=1)
    off = np.abs(R[iu])
    STATS["F13"] = dict(min_corr=float(R.min()), frac_pairs_abs_gt_0_9=float((off > 0.9).mean()),
                        frac_pairs_abs_gt_0_99=float((off > 0.99).mean()),
                        corr_adjacent_mean=float(np.mean([R[i, i + 1] for i in range(199)])),
                        corr_400_vs_798=float(R[0, -1]))
    ev = np.linalg.eigvalsh(np.cov((X - X.mean(0)) / X.std(0), rowvar=False))[::-1]
    STATS["F13"]["n_comp_99pct_var"] = int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.99) + 1)


def dataset_summary(ds, tds):
    spec_raw = data.load_spectra_raw()
    spec = data.load_spectra()
    lab = data.load_lab()
    nr = ds.n_real()
    org_n = int(ds.meta.org_sampled.sum())
    rows = [
        ("Espectros (crudo)", len(spec_raw), spec_raw.ts.dt.date.nunique(), "200 bandas, 400-798 nm"),
        ("Espectros válidos (tras P08)", len(spec), spec.ts.dt.date.nunique(), "valid_data=1, sin NaN"),
        ("Laboratorio mg/L (crudo)", 529, pd.to_datetime(pd.read_csv(C.LAB_CSV).timestamp_iso).dt.date.nunique(), "4 timestamps duplicados"),
        ("Laboratorio mg/L (dedup, P09)", len(lab), lab.ts.dt.date.nunique(), "media por timestamp"),
        ("Unión espectro-lab (inner exacto)", len(ds), len(set(ds.day)), f"{org_n} con orgánicos"),
        ("Unión espectro-turbidez sensor", len(tds), len(set(tds.day)), "FNU, solo válidos"),
    ]
    pd.DataFrame(rows, columns=["conjunto", "filas", "dias", "nota"]).to_csv(C.MET / "dataset_resumen.csv", index=False)
    cov = pd.read_csv(C.MET / "eda_cobertura_targets.csv")
    cov["evaluable_regresion"] = cov.n_numeric >= C.MIN_REAL_VALUES
    cov.to_csv(C.MET / "eda_cobertura_targets.csv", index=False)
    y = tds.Y[:, 0]
    STATS["turbidez_clases"] = dict(lt50=int((y < 50).sum()), mid=int(((y >= 50) & (y <= 150)).sum()), gt150=int((y > 150).sum()))
    STATS["lab_n_real"] = nr


def main():
    C.set_seed()
    ds = data.build_lab_dataset()
    tds = data.build_turbidity_dataset()
    f01_mean_spectra()
    f02_spectra_by_turbidity(tds)
    f03_timeseries(tds)
    f04_coverage(ds)
    f05_correlations()
    f06_band_correlation(ds)
    f07_ntu_fnu()
    f08_distributions()
    f09_loq_fraction(ds)
    pc1 = f10_pca(tds)
    f11_acf(pc1)
    f12_class_balance(ds)
    f13_band_corr(tds)
    dataset_summary(ds, tds)
    (C.MET / "eda_stats.json").write_text(json.dumps(STATS, indent=2, default=float, ensure_ascii=False))
    print(json.dumps({k: v for k, v in STATS.items() if k != "F06"}, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
