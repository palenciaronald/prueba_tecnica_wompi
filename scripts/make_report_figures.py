"""Figures for the technical report and the slides that the notebooks do not already save.

Run: uv run python scripts/make_report_figures.py   (reads reports/artifacts/, writes reports/figures/)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pricerange.data.load import load_raw  # noqa: E402
from pricerange.data.split import make_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART, FIG = ROOT / "reports" / "artifacts", ROOT / "reports" / "figures"

t = pd.read_csv(ART / "tournament_summary.csv")
t = t[~t.baseline].sort_values("cost_per_1000").head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 4.2))
colors = ["#2262ab" if v == json.loads((ART / "selection.json").read_text()).get("variant", t.variante.iloc[-1]) else "#c9a227" if v == "lgbm_rounded|none" else "#9aa0a6" for v in t.variante]
ax.barh(t.variante.str.replace("|none", " (sin texto)").str.replace("|svd", " (con texto)"), t.cost_per_1000,
        xerr=t.cost_per_1000_std, color=colors, capsize=2)
ax.axvline(1000, color="gray", ls="--", lw=1)
ax.text(1000, -0.9, " revisar todo", color="gray", fontsize=8)
ax.set_xlabel("costo por 1.000 inmuebles, validación cruzada (menor es mejor)")
ax.set_xlim(700, max(1050, t.cost_per_1000.max() + 60))
ax.set_title("Torneo: los 10 modelos más baratos (azul: elegido; dorado: regresión redondeada)", fontsize=9)
plt.tight_layout()
plt.savefig(FIG / "tournament_cost.png", dpi=150)
plt.close(fig)

r = json.loads((ART / "test_results.json").read_text())
pol = pd.DataFrame(r["policies_test"])
print("figures written; policies on test:", pol[["politica", "costo_por_1000"]].round(0).to_dict("records"))


# --- Exploratory figures (development set only, aggregates only: no individual rows are drawn)
dev, _ = make_split(load_raw())
order = ["0-250000", "250000-350000", "350000-450000", "450000-650000", "650000+"]
short = ["<250k", "250-350k", "350-450k", "450-650k", "650k+"]

panels = [
    ("lotSizeSqFt", "Tamaño del lote (pies², escala log)"),
    ("yearBuilt", "Año de construcción"),
    ("avgSchoolRating", "Calificación escolar promedio"),
    ("MedianStudentsPerTeacher", "Estudiantes por docente"),
    ("numOfBathrooms", "Baños"),
    ("numOfBedrooms", "Habitaciones"),
]
fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
for ax, (col, title) in zip(axes.flat, panels, strict=True):
    v = dev[col].dropna()
    if col == "lotSizeSqFt":
        ax.hist(v, bins=np.logspace(np.log10(v.min()), np.log10(v.max()), 40), color="#2262ab")
        ax.set_xscale("log")
    elif col.startswith("numOf"):
        c = v.clip(upper=6).value_counts().sort_index()
        ax.bar(c.index, c.values, width=0.4, color="#2262ab")
    else:
        ax.hist(v, bins=25, color="#2262ab")
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
plt.tight_layout()
plt.savefig(FIG / "eda_distributions.png", dpi=170)
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
panels[1] = ("longitude", "Longitud")
for ax, (col, title) in zip(axes.flat, panels, strict=True):
    ax.boxplot([dev.loc[dev.priceRange == k, col].dropna() for k in order], showfliers=False)
    ax.set_xticks(range(1, 6), short, fontsize=7)
    ax.set_title(title, fontsize=9)
    ax.tick_params(axis="y", labelsize=7)
plt.tight_layout()
plt.savefig(FIG / "eda_by_range.png", dpi=170)
plt.close(fig)


# --- Segmentation (notebook 02) and diagnosis (notebook 07). Development set only; cells and intervals, never rows.
seg_path = ART / "segmentation.json"
if seg_path.exists():
    from sklearn.preprocessing import RobustScaler

    from pricerange.segmentation import SegmentationModel, order_labels, pca_projection, segment_matrix
    from pricerange.segmentation.plots import (
        plot_group_metrics,
        plot_overfit_and_curve,
        plot_paired,
        plot_projection_and_map,
        plot_range_by_group,
        plot_segment_errors,
        plot_sweep,
    )

    seg = json.loads(seg_path.read_text())
    sweeps = {n: pd.DataFrame(v) for n, v in seg["barrido"].items()}
    nulls = {n: pd.DataFrame(v) for n, v in seg["silueta_nula"].items()}
    fig = plot_sweep(sweeps, nulls)
    fig.savefig(FIG / "seg_sweep.png", dpi=150)
    plt.close(fig)

    dev = dev.reset_index(drop=True)
    model = SegmentationModel(seg["k"], seg["use_geo"]).fit(dev)
    lab = order_labels(dev, model.labels_)
    mat, _, _ = segment_matrix(dev, seg["use_geo"])
    coords, ratio = pca_projection(RobustScaler().fit_transform(mat))
    fig = plot_projection_and_map(coords, ratio, lab, dev.latitude.to_numpy(), dev.longitude.to_numpy(), seg["k"])
    fig.savefig(FIG / "seg_pca_map.png", dpi=150)
    plt.close(fig)
    ct = pd.crosstab(lab, dev.priceRange, normalize="index").reindex(columns=order)
    fig = plot_range_by_group(ct)
    fig.savefig(FIG / "seg_range_by_group.png", dpi=150)
    plt.close(fig)

if (ART / "diagnostic.json").exists():
    diag = json.loads((ART / "diagnostic.json").read_text())
    fig = plot_group_metrics(pd.read_csv(ART / "diag_group_performance.csv"))
    fig.savefig(FIG / "diag_group_metrics.png", dpi=150)
    plt.close(fig)
    alt = pd.read_csv(ART / "diag_alternatives.csv")
    short_cfg = {"principal": "K=2 sin ubicación", "con la otra versión de ubicación": "K=2 con ubicación"}
    short_cfg = alt.configuracion.map(lambda c: short_cfg.get(c, "K=3 sin ubicación"))
    forest = pd.DataFrame({"etiqueta": short_cfg + " · " + alt.enfoque, "diff": alt.diferencia,
                           "lo": alt["IC inf."], "hi": alt["IC sup."]})
    fig = plot_paired(forest)
    fig.savefig(FIG / "diag_alternatives.png", dpi=150)
    plt.close(fig)
    fig = plot_overfit_and_curve(pd.read_csv(ART / "diag_overfit.csv"), pd.read_csv(ART / "diag_learning_curve.csv"))
    fig.savefig(FIG / "diag_overfit_curve.png", dpi=150)
    plt.close(fig)
    fig = plot_segment_errors(pd.read_csv(ART / "diag_segment_errors.csv"))
    fig.savefig(FIG / "diag_segment_errors.png", dpi=150)
    plt.close(fig)
    print("segmentation and diagnosis figures written")

# Response variable: share of each price range (development set)
share = dev["priceRange"].value_counts(normalize=True).reindex(order) * 100
fig, ax = plt.subplots(figsize=(7, 3.2))
bars = ax.bar(["0–250k", "250–350k", "350–450k", "450–650k", "650k o más"], share, color="#2262ab", width=0.68)
ax.bar_label(bars, labels=[f"{v:.1f} %".replace(".", ",") for v in share], padding=3, fontsize=9)
ax.set_ylim(0, share.max() * 1.18)
ax.set_yticks([])
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(length=0, labelsize=9)
ax.set_xlabel("rango de precio", fontsize=9)
plt.tight_layout()
plt.savefig(FIG / "target_distribution.png", dpi=200)
plt.close(fig)
