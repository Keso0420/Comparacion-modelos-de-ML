"""Figuras F20–F31 a partir de los CSV/JSON de resultados/ (sin recomputar modelos)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve

from . import config as C
from .interpret import BLOCK
from .plotting import MODEL_COLORS, MODEL_LABELS, PAL, plt, save

MET = C.MET
ORDER = ["dummy", "ridge", "pls", "rf", "single_token", "patch"]
OUT: dict = {}


def rd(name):
    return pd.read_csv(MET / f"{name}.csv")


def fold_rows(d):
    return d[d.fold.astype(str) != "pooled"]


def pooled_rows(d):
    return d[d.fold.astype(str) == "pooled"]


def hist(name):
    return json.loads((MET / f"{name}_hist.json").read_text())


# ----------------------------------------------------------------------------
def f20_loss_curves():
    H = {**hist("turbidez"), **hist("regresion"), **hist("clasificacion")}
    panels = [("reg|by_day", "Turbidez sensor, por día (MSE)"), ("reg|random", "Turbidez sensor, aleatorio (MSE)"),
              ("cls|by_day", "Turbidez: clasificador directo (BCE)"), ("mgl|by_day", "9 objetivos mg/L (MSE enmascarada)"),
              ("organicos|loo_day", "Orgánicos log1p, LODO (MSE enm.)"), ("jerarquico|loo_day", "Jerárquico orgánicos (BCE enm.)")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    be = {}
    for ax, (pref, ttl) in zip(axes.ravel(), panels):
        for key, mods in H.items():
            if not key.startswith(pref + "|"):
                continue
            for m, h in mods.items():
                if m not in ("single_token", "patch"):
                    continue
                c = MODEL_COLORS[m]
                ax.plot(h["train"], color=c, lw=0.8, alpha=0.6)
                ax.plot(h["val"], color=c, lw=0.8, alpha=0.6, ls="--")
                be.setdefault(pref, {}).setdefault(m, []).append((h["best_epoch"] + 1, len(h["train"])))
        ax.set_yscale("log")
        ax.set(title=ttl, xlabel="Época", ylabel="Pérdida")
    from matplotlib.lines import Line2D
    axes[0, 0].legend(handles=[Line2D([], [], color=MODEL_COLORS["patch"], label="Patch"), Line2D([], [], color=MODEL_COLORS["single_token"], label="1 token"),
                               Line2D([], [], color="k", ls="-", label="train"), Line2D([], [], color="k", ls="--", label="val")], fontsize=7)
    save(fig, "F20_curvas_de_perdida")
    OUT["F20_mejor_epoca"] = {p: {m: dict(mejor_media=float(np.mean([a for a, _ in v])), epocas_corridas_media=float(np.mean([b for _, b in v])), n=len(v))
                                  for m, v in d.items()} for p, d in be.items()}


def f21_pred_vs_real():
    o = pd.read_csv(MET / "turbidez_oof.csv")
    o = o[(o.split == "by_day") & o.model.isin(ORDER)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), ORDER):
        d = o[o.model == m]
        ax.scatter(d.y, d.pred, s=3, alpha=0.25, color=MODEL_COLORS[m])
        lim = [0, max(d.y.max(), d.pred.max())]
        ax.plot(lim, lim, "k--", lw=0.8)
        r2 = 1 - ((d.y - d.pred) ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum()
        ax.set(title=f"{MODEL_LABELS[m]} (R²={r2:.3f})", xlabel="Turbidez real (FNU)", ylabel="Predicción (FNU)")
    save(fig, "F21_predicho_vs_real_turbidez")


def f22_residuals():
    o = pd.read_csv(MET / "turbidez_oof.csv", parse_dates=["ts"])
    o = o[(o.split == "by_day") & o.model.isin(["ridge", "pls", "rf", "single_token", "patch"])].copy()
    o["res"] = o.pred - o.y
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    d = o[o.model == "patch"]
    ax[0].scatter(d.ts, d.res, s=2, alpha=0.3, color=PAL["blue"])
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set(ylabel="Residuo (pred − real, FNU)", title="Residuos del Transformer Patch (split por día)")
    stats = {}
    for m in ["ridge", "pls", "rf", "single_token", "patch"]:
        d = o[o.model == m].set_index("ts").sort_index()
        wk = d.res.resample("7D").mean()
        ax[1].plot(wk.index, wk.values, color=MODEL_COLORS[m], label=MODEL_LABELS[m], marker="o", ms=3, lw=1)
        cnt = d.res.resample("7D").count()
        stats[m] = dict(sesgo_medio=float(d.res.mean()), sd_sesgo_semanal=float(wk.std()), max_abs_sesgo_semanal=float(wk.abs().max()),
                        sd_semanal_esperado_iid=float(d.res.std() / np.sqrt(cnt[cnt > 0].mean())))
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set(ylabel="Residuo medio semanal (FNU)", title="Sesgo semanal por modelo")
    ax[1].legend(ncol=5, fontsize=7)
    save(fig, "F22_residuos_en_el_tiempo")
    OUT["F22"] = stats


def f23_leakage():
    d = fold_rows(rd("fuga_temporal"))
    targets = ["turbimax_turbidity_fnu", "lab_doc_mg_l", "lab_nh4_mg_l", "lab_so4_mg_l"]
    models = ["ridge", "pls", "rf", "single_token", "patch"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharey="row")
    res = []
    for r, met in enumerate(("r2", "auc")):
        for c, t in enumerate(targets):
            ax = axes[r, c]
            for k, sk in enumerate(("random", "by_day")):
                mu = [d[(d.target == t) & (d.split == sk) & (d.model == m)][met].mean() for m in models]
                sd = [d[(d.target == t) & (d.split == sk) & (d.model == m)][met].std() for m in models]
                ax.bar(np.arange(len(models)) + (k - 0.5) * 0.38, mu, 0.38, yerr=sd, capsize=2,
                       color=PAL["red"] if sk == "random" else PAL["blue"], label="aleatorio" if sk == "random" else "por día")
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([MODEL_LABELS[m].replace("Transformer ", "T. ") for m in models], rotation=30, ha="right", fontsize=7)
            ax.set_title(f"{C.short(t) if t.startswith('lab_') else 'turbidez sensor'} — {met.upper().replace('R2', 'R²')}")
            if r == 0 and c == 0:
                ax.legend(fontsize=7)
    for t in targets:
        for m in models:
            a = d[(d.target == t) & (d.model == m)]
            res.append(dict(target=t, model=m, **{f"{k}_{sk}": a[a.split == sk][k].mean() for k in ("r2", "auc") for sk in ("random", "by_day")}))
    save(fig, "F23_fuga_temporal")
    df = pd.DataFrame(res)
    df["d_r2"] = df.r2_by_day - df.r2_random
    df["d_auc"] = df.auc_by_day - df.auc_random
    df.to_csv(MET / "fuga_delta.csv", index=False)


def f24_r2_heatmap():
    d = rd("regresion_mgl")
    fr, pr = fold_rows(d), pooled_rows(d)
    targets = C.MG_L_TARGETS
    mu = fr.groupby(["target", "model"]).r2.mean().unstack().reindex(index=targets, columns=ORDER)
    sd = fr.groupby(["target", "model"]).r2.std().unstack().reindex(index=targets, columns=ORDER)
    pl = pr.set_index(["target", "model"]).r2.unstack().reindex(index=targets, columns=ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, M, S, ttl in ((axes[0], mu, sd, "R² medio entre folds (± desv.)"), (axes[1], pl, None, "R² con predicciones fuera de fold agrupadas")):
        im = ax.imshow(M.values.astype(float), cmap="RdYlBu", vmin=-0.5, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                txt = f"{v:.2f}" + (f"\n±{S.values[i, j]:.2f}" if S is not None else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels([MODEL_LABELS[m].replace("Transformer ", "T. ") for m in ORDER], rotation=30, ha="right")
        n = d.drop_duplicates("target").set_index("target").n_real_total
        ax.set_yticks(range(len(targets)))
        ax.set_yticklabels([f"{C.short(t)} (n={n[t]})" for t in targets])
        ax.set_title(ttl)
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8)
    save(fig, "F24_r2_por_objetivo_y_modelo")


def f25_organics():
    d = rd("regresion_organicos")
    pr = pooled_rows(d)
    names = C.NG_L_TARGETS
    nreal = d.drop_duplicates("target").set_index("target").n_real_total
    pl = pr.set_index(["target", "model"]).r2.unstack().reindex(index=names, columns=ORDER)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    M = pl.values.astype(float).copy()
    im = ax.imshow(M, cmap="RdYlBu", vmin=-1, vmax=1, aspect="auto")
    for i, t in enumerate(names):
        ev = nreal[t] >= C.MIN_REAL_VALUES
        for j in range(len(ORDER)):
            ax.text(j, i, f"{M[i, j]:.2f}" if ev else "n/e", ha="center", va="center", fontsize=7, color="k" if ev else PAL["grey"])
        if not ev:
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), len(ORDER), 1, fill=True, color="white", alpha=0.7, zorder=2))
            ax.text(len(ORDER) / 2 - 0.5, i, "no evaluable (n<30)", ha="center", va="center", fontsize=7, color=PAL["grey"], zorder=3)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([MODEL_LABELS[m].replace("Transformer ", "T. ") for m in ORDER], rotation=30, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{C.short(t)} (n={nreal[t]})" for t in names], fontsize=8)
    ax.set_title("Orgánicos (log1p): R² leave-one-day-out, agrupado")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "F25_organicos_loo_dia")


def f26_roc():
    o = pd.read_csv(MET / "turbidez_oof.csv")
    o = o[o.split == "by_day"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    auc = {}
    for m in ["ridge", "pls", "rf", "single_token", "patch"]:
        d = o[o.model == m]
        d = d[(d.y < 50) | (d.y > 150)]
        fpr, tpr, _ = roc_curve((d.y > 150).astype(int), d.pred)
        ax[0].plot(fpr, tpr, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
    for m in ["logreg", "rf", "single_token", "patch"]:
        d = o[o.model == m + "_directo"]
        fpr, tpr, _ = roc_curve((d.y > 150).astype(int), d.pred)
        ax[1].plot(fpr, tpr, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
    for a, ttl in zip(ax, ("Regresión umbralizada (score = turbidez predicha)", "Clasificador directo (probabilidad)")):
        a.plot([0, 1], [0, 1], "k--", lw=0.7)
        a.set(xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos", title=ttl)
        a.legend(fontsize=7, loc="lower right")
        a.set_xlim(-0.01, 1)
        a.set_ylim(0, 1.01)
    fig.suptitle("Turbidez, extremos <50 vs >150 FNU, split por día (agrupado de 5 folds)")
    save(fig, "F26_roc_turbidez_extremos")


def _cm(ax, y, pred, ttl):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["bajo", "alto"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["bajo", "alto"])
    ax.set(xlabel="Predicho", ylabel="Real", title=ttl)
    ax.grid(False)


def f27_confusion():
    o = pd.read_csv(MET / "turbidez_oof.csv")
    o = o[o.split == "by_day"]
    c = pd.read_csv(MET / "clasificacion_mediana_oof.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    d = o[(o.model == "patch") & ((o.y < 50) | (o.y > 150))]
    _cm(axes[0, 0], (d.y > 150).astype(int), (d.pred > 150).astype(int), "Turbidez sensor: regresión Patch\numbralizada en 150 FNU")
    d = o[o.model == "patch_directo"]
    _cm(axes[0, 1], (d.y > 150).astype(int), (d.pred > 0.5).astype(int), "Turbidez sensor:\nclasificador directo Patch")
    axes[0, 2].axis("off")
    for ax, t in zip(axes[1], ["lab_turbidity_ntu", "lab_doc_mg_l", "lab_nh4_mg_l"]):
        d = c[(c.exp == "clas_mgl") & (c.target == t) & (c.model == "patch")]
        _cm(ax, d.y.astype(int), (d.score > 0.5).astype(int), f"{C.short(t)}: clasificador Patch\n(alto = > mediana de train)")
    axes[0, 2].text(0.5, 0.5, "Las matrices de otros objetivos\nestán en resultados/metricas\n(clasificacion_mediana.csv)", ha="center", va="center", fontsize=8)
    save(fig, "F27_matrices_de_confusion")


def f28_detection():
    d = pooled_rows(rd("clasificacion_jerarquica"))
    d = d[d.target.str.endswith("|deteccion")].copy()
    d["comp"] = d.target.str.replace("|deteccion", "", regex=False)
    names = C.NG_L_TARGETS
    models = ["logreg", "rf", "patch"]
    nb = d[d.model == "patch"].set_index("comp")[["n_pos", "n_neg"]]
    ev = {t: (nb.loc[t, "n_pos"] >= C.MIN_POS_NEG and nb.loc[t, "n_neg"] >= C.MIN_POS_NEG) for t in names}
    fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    x = np.arange(len(names))
    for k, m in enumerate(models):
        for r, met in enumerate(("auc", "f1")):
            v = [d[(d.comp == t) & (d.model == m)][met].values[0] if ev[t] else np.nan for t in names]
            ax[r].bar(x + (k - 1) * 0.27, v, 0.27, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
    ax[0].axhline(0.5, color="k", ls="--", lw=0.7)
    ax[0].set(ylabel="AUC", title="Detección (numérico vs <LOQ), leave-one-day-out, agrupado")
    ax[1].set(ylabel="F1 (clase detectado)")
    ax[0].legend(ncol=3, fontsize=7)
    ax[2].bar(x, [nb.loc[t, "n_pos"] for t in names], color=PAL["blue"], label="detectado (numérico)")
    ax[2].bar(x, [nb.loc[t, "n_neg"] for t in names], bottom=[nb.loc[t, "n_pos"] for t in names], color=PAL["orange"], label="<LOQ")
    ax[2].set(ylabel="Filas muestreadas (84)", title="Balance de clases (gris = no evaluable según P18: <8 positivos o <8 negativos)")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([C.short(t) + ("" if ev[t] else " (n/e)") for t in names], rotation=70, ha="right")
    ax[2].legend(fontsize=7)
    for i, t in enumerate(names):
        if not ev[t]:
            for a in ax:
                a.axvspan(i - 0.5, i + 0.5, color="#DDDDDD", alpha=0.6, zorder=0)
    save(fig, "F28_deteccion_por_compuesto")


def f29_importance():
    corr = pd.read_csv(MET / "eda_spearman_banda_objetivo.csv", index_col=0)
    items = [("turbidez", "Turbidez sensor (FNU)", "importancia_turbidez", None),
             ("turb_lab", "Turbidez laboratorio (NTU)", "importancia_turbidity", "lab_turbidity_ntu"),
             ("doc", "DOC", "importancia_doc", "lab_doc_mg_l"),
             ("nh4", "NH4", "importancia_nh4", "lab_nh4_mg_l")]
    fig, axes = plt.subplots(len(items), 1, figsize=(10, 10), sharex=True)
    stats = {}
    for ax, (key, ttl, fn, tgt) in zip(axes, items):
        t = pd.read_csv(MET / f"{fn}.csv")
        wl = (t.wl_start_nm + 4).values
        imp = t.imp_mean.clip(lower=0).values
        vip = t.vip_pls_mean.values
        if tgt is None:
            ds_corr = None
        else:
            ds_corr = corr[tgt].abs().values.reshape(-1, BLOCK).mean(1)
        norm = lambda a: a / (np.nanmax(a) + 1e-12)
        ax.plot(wl, norm(imp), color=PAL["blue"], label="Permutación (Transformer Patch)")
        ax.plot(wl, norm(vip), color=PAL["green"], label="VIP (PLS)")
        if ds_corr is not None:
            ax.plot(wl, norm(ds_corr), color=PAL["orange"], label="|ρ Spearman| banda–objetivo (F06)")
        ax.set(ylabel="Importancia normalizada", title=ttl)
        ax.legend(fontsize=7, ncol=3)
        stats[key] = dict(wl_max_patch=int(wl[np.argmax(imp)]), wl_max_vip=int(wl[np.argmax(vip)]),
                          spearman_patch_vip=float(pd.Series(imp).corr(pd.Series(vip), method="spearman")))
        if ds_corr is not None:
            stats[key]["wl_max_corr"] = int(wl[np.argmax(ds_corr)])
            stats[key]["spearman_patch_corr"] = float(pd.Series(imp).corr(pd.Series(ds_corr), method="spearman"))
            stats[key]["spearman_vip_corr"] = float(pd.Series(vip).corr(pd.Series(ds_corr), method="spearman"))
        stats[key]["frac_imp_400_500"] = float(imp[wl < 500].sum() / (imp.sum() + 1e-12))
    axes[-1].set_xlabel("Longitud de onda (nm)")
    save(fig, "F29_importancia_por_bandas")
    OUT["F29"] = stats


def f30_paper():
    b1, b2 = pd.read_csv(C.BASE_RES / "v1_final.csv"), pd.read_csv(C.BASE_RES / "v2_final.csv")
    cr = rd("turbidez_clasificacion")
    cr = cr[(cr.split == "by_day") & (cr.fold.astype(str) == "pooled")]
    def corr(model, task):
        a = cr[(cr.model == model) & (cr.task == task)].iloc[0]
        return a.f1, a.auc
    bars = [("Paper (LSTM)", 0.549, 0.688, 0, 0)]
    for nm, b in (("Original v1\n(aleatorio)", b1), ("Original v2\n(aleatorio)", b2)):
        f1 = b[b.metric == "f1"].value
        au = b[b.metric == "auc"].value
        bars.append((nm, f1.mean(), au.mean(), f1.std(), au.std()))
    for nm, m, tk in (("Corregido: Patch\nregr. umbralizada\n(por día)", "patch", "umbral_regresion_ext_50_150"),
                      ("Corregido: Ridge\nregr. umbralizada\n(por día)", "ridge", "umbral_regresion_ext_50_150"),
                      ("Corregido: Patch\nclasif. directo\n(por día)", "patch", "clasificador_directo"),
                      ("Corregido: Reg. log.\nclasif. directo\n(por día)", "logreg", "clasificador_directo")):
        f1, au = corr(m, tk)
        bars.append((nm, f1, au, 0, 0))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(bars))
    ax.bar(x - 0.2, [b[1] for b in bars], 0.4, yerr=[b[3] for b in bars], color=PAL["orange"], label="F1", capsize=2)
    ax.bar(x + 0.2, [b[2] for b in bars], 0.4, yerr=[b[4] for b in bars], color=PAL["blue"], label="AUC", capsize=2)
    for i, b in enumerate(bars):
        ax.text(i - 0.2, b[1] + 0.01, f"{b[1]:.2f}", ha="center", fontsize=7)
        ax.text(i + 0.2, b[2] + 0.01, f"{b[2]:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars], fontsize=7)
    ax.set(ylim=(0, 1.1), title="Turbidez: F1 y AUC (clase alta >150 vs baja <50). NO son comparaciones equivalentes (ver texto)")
    ax.legend()
    save(fig, "F30_comparacion_con_paper")
    OUT["F30"] = [dict(nombre=b[0].replace("\n", " "), f1=b[1], auc=b[2], f1_sd=b[3], auc_sd=b[4]) for b in bars]


def f31_seed_variability():
    r = pd.read_csv(C.BASE_RES / "regresion.csv")
    c = pd.read_csv(C.BASE_RES / "clasification.csv")
    v = pd.concat([pd.read_csv(C.BASE_RES / "v1_final.csv"), pd.read_csv(C.BASE_RES / "v2_final.csv")])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    tg = C.MG_L_TARGETS + C.NG_L_TARGETS[:0]
    d = r[(r.task == "regresion") & (r.metric == "r2") & r.target.isin(tg)]
    for k, t in enumerate(tg):
        vals = d[d.target == t].value.values
        ax[0].scatter([k] * len(vals), vals, color=PAL["blue"], s=18)
        ax[0].plot([k, k], [vals.min(), vals.max()], color=PAL["blue"], lw=1)
    ax[0].set_xticks(range(len(tg)))
    ax[0].set_xticklabels([C.short(t) for t in tg], rotation=60, ha="right")
    ax[0].set(ylabel="R² (3 corridas, sin semilla)", title="regresion.py: R² mg/L por corrida")
    tg2 = C.MG_L_TARGETS
    d = c[(c.metric == "auc") & c.target.isin(tg2)]
    for k, t in enumerate(tg2):
        vals = d[d.target == t].value.values
        ax[1].scatter([k] * len(vals), vals, color=PAL["orange"], s=18)
        ax[1].plot([k, k], [vals.min(), vals.max()], color=PAL["orange"], lw=1)
    ax[1].set_xticks(range(len(tg2)))
    ax[1].set_xticklabels([C.short(t) for t in tg2], rotation=60, ha="right")
    ax[1].set(ylabel="AUC (3 corridas)", title="clasification.py: AUC mg/L por corrida")
    lab = []
    for s, nm in (("v1_final", "v1"), ("v2_final", "v2")):
        for met in ("r2", "f1", "auc"):
            vals = v[(v.script == s) & (v.metric == met)].value.values
            if len(vals):
                lab.append(f"{nm}\n{met}")
                k = len(lab) - 1
                ax[2].scatter([k] * len(vals), vals, color=PAL["green"], s=18)
    ax[2].set_xticks(range(len(lab)))
    ax[2].set_xticklabels(lab)
    ax[2].set(title="turbidez/v1 y v2: métricas por corrida")
    save(fig, "F31_variabilidad_semillas_originales")
    sd = {}
    d = r[(r.task == "regresion") & (r.metric == "r2")]
    sd["regresion_r2_sd_media"] = float(d.groupby("target").value.std().mean())
    sd["regresion_r2_rango_max"] = float((d.groupby("target").value.max() - d.groupby("target").value.min()).max())
    sd["regresion_target_rango_max"] = str((d.groupby("target").value.max() - d.groupby("target").value.min()).idxmax())
    OUT["F31"] = sd


def f32_drift():
    d = fold_rows(rd("deriva_temporal"))
    bt = fold_rows(rd("turbidez_regresion"))
    bl = fold_rows(rd("regresion_mgl"))
    targets = [("turbimax_turbidity_fnu", "turbidez sensor"), ("lab_turbidity_ntu", "turbidez lab."), ("lab_doc_mg_l", "DOC"),
               ("lab_nh4_mg_l", "NH4"), ("lab_so4_mg_l", "SO4")]
    models = ["ridge", "pls", "rf", "single_token", "patch"]
    kinds = [("by_day", "por día", PAL["blue"]), ("blocks", "bloques contiguos", PAL["orange"]), ("forward", "hacia adelante", PAL["red"])]
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.2), sharey=True)
    for ax, (t, tl) in zip(axes, targets):
        for k, (sk, lab, col) in enumerate(kinds):
            mu, sd = [], []
            for m in models:
                if sk == "by_day":
                    a = (bt[(bt.split == "by_day") & (bt.model == m)] if t.startswith("turb") else bl[(bl.target == t) & (bl.model == m)]).r2
                else:
                    a = d[(d.target == t) & (d.split == sk) & (d.model == m)].r2
                mu.append(a.mean()); sd.append(a.std())
            ax.bar(np.arange(len(models)) + (k - 1) * 0.27, mu, 0.27, yerr=sd, capsize=2, color=col, label=lab)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([MODEL_LABELS[m].replace("Transformer ", "T. ") for m in models], rotation=40, ha="right", fontsize=7)
        ax.set_title(tl)
    axes[0].set_ylabel("R² (media entre folds)")
    axes[0].legend(fontsize=7)
    save(fig, "F32_deriva_temporal")


def main():
    for f in (f20_loss_curves, f32_drift, f21_pred_vs_real, f22_residuals, f23_leakage, f24_r2_heatmap, f25_organics, f26_roc,
              f27_confusion, f28_detection, f29_importance, f30_paper, f31_seed_variability):
        try:
            f()
        except Exception as e:      # no ocultar: informar qué figura falló
            import traceback
            print(f"[ERROR] {f.__name__}: {e}")
            traceback.print_exc()
    (MET / "figs_models_stats.json").write_text(json.dumps(OUT, indent=2, default=float, ensure_ascii=False))


if __name__ == "__main__":
    main()
