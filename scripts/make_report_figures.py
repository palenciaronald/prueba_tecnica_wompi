"""Figures for the technical report and the slides that the notebooks do not already save.

Run: uv run python scripts/make_report_figures.py   (reads reports/artifacts/, writes reports/figures/)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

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
ax.set_title("Torneo: los 10 modelos más baratos (azul: elegido; dorado: LightGBM de regresión redondeada)", fontsize=9)
plt.tight_layout()
plt.savefig(FIG / "tournament_cost.png", dpi=150)
plt.close(fig)

r = json.loads((ART / "test_results.json").read_text())
pol = pd.DataFrame(r["policies_test"])
print("figures written; policies on test:", pol[["politica", "costo_por_1000"]].round(0).to_dict("records"))
