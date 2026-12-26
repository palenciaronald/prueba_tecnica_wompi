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
