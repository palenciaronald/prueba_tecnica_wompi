"""Monitoring simulation on the SIMULATED production partition (never used to train or select anything).

Everything produced here is labelled as simulated: the drifted batch is the same kind of property data with one injected
fault (the lot size arrives in square metres instead of square feet), and the real prices are the true labels of the
simulated partition released with a lag. The point is to show which alert fires and what action it triggers, not to claim
anything about real drift.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from pricerange.config import load_config
from pricerange.lake import write_actuals, write_predictions, write_raw_batch
from pricerange.monitoring.joins import latest_prediction_before_sale
from pricerange.monitoring.run import batch_stability, performance_by_batch, recommend
from pricerange.predict import load_artifact, predict_frame

SQFT_TO_SQM = 0.092903


def make_weekly_batches(sim: pd.DataFrame, n_weeks: int = 4, start: str = "2026-01-05", updated_share: float = 0.15,
                        seed: int = 42) -> list[dict]:
    """Split the simulated partition into weekly batches. From week 2 on, a share of the properties already scored come
    back as UPDATED listings (same ``uid``, new description), so a ``uid`` can appear in several batches."""
    rng = np.random.default_rng(seed)
    target = load_config("data")["target"]
    shuffled = sim.iloc[rng.permutation(len(sim))].reset_index(drop=True)
    chunks = [shuffled.iloc[idx].reset_index(drop=True) for idx in np.array_split(np.arange(len(shuffled)), n_weeks)]
    seen: list[pd.DataFrame] = []
    out = []
    for k, chunk in enumerate(chunks):
        scoring = (date.fromisoformat(start) + timedelta(weeks=k)).isoformat()
        batch = chunk.copy()
        batch["_updated"] = False
        if seen and updated_share > 0:
            prev = pd.concat(seen)
            pick = prev.iloc[rng.choice(len(prev), size=max(1, int(updated_share * len(chunk))), replace=False)].copy()
            pick["description"] = pick["description"].fillna("") + " Updated listing."
            pick["_updated"] = True
            batch = pd.concat([batch, pick], ignore_index=True)
        seen.append(chunk)
        out.append({"week": k + 1, "scoring_date": scoring, "updated": batch.pop("_updated").to_numpy(),
                    "batch": batch.drop(columns=[target]).reset_index(drop=True),
                    "truth": batch[["uid", target]].drop_duplicates("uid")})
    return out


def inject_unit_error(batch: pd.DataFrame) -> pd.DataFrame:
    """SIMULATED FAULT: the lot size arrives in square metres instead of square feet (about ten times smaller)."""
    out = batch.copy()
    out["lotSizeSqFt"] = out["lotSizeSqFt"] * SQFT_TO_SQM
    return out


def release_actuals(batches: list[dict], min_lag_days: int = 14, max_lag_days: int = 42, seed: int = 42) -> pd.DataFrame:
    """Real prices with lag: each ``uid`` is sold between ``min_lag_days`` and ``max_lag_days`` after its FIRST scoring."""
    rng = np.random.default_rng(seed)
    target = load_config("data")["target"]
    first: dict = {}
    truth: dict = {}
    for b in batches:
        for uid, rng_label in zip(b["truth"]["uid"], b["truth"][target], strict=True):
            first.setdefault(uid, b["scoring_date"])
            truth[uid] = rng_label
    rows = []
    for uid, sd in first.items():
        sale = date.fromisoformat(sd) + timedelta(days=int(rng.integers(min_lag_days, max_lag_days + 1)))
        rows.append({"uid": uid, target: truth[uid], "sale_date": sale.isoformat()})
    return pd.DataFrame(rows)


def run_simulation(sim: pd.DataFrame, model_dir=None, lake_dir=None, drift_week: int = 3, n_weeks: int = 4,
                   start: str = "2026-01-05") -> dict:
    """Score ``n_weeks`` weekly batches (one with the injected fault), monitor each at scoring time and, once prices
    arrive with their lag, measure performance. Returns a dict with every table; writes the lake when ``lake_dir`` is given."""
    cfg = load_config("monitoring")
    model, meta = load_artifact(model_dir)
    batches = make_weekly_batches(sim, n_weeks, start)
    weekly, preds_all, history = [], [], []
    for b in batches:
        drifted = b["week"] == drift_week
        scored_input = inject_unit_error(b["batch"]) if drifted else b["batch"]
        pred = predict_frame(scored_input, scoring_date=b["scoring_date"], artifact=(model, meta))
        if lake_dir:
            name = "batch_SIMULATED_DRIFT.csv" if drifted else "batch.csv"
            write_raw_batch(scored_input, lake_dir, b["scoring_date"], name)
            write_predictions(pred, lake_dir)
        stab = batch_stability(pred, scored_input, meta, cfg)
        stab.update(week=b["week"], scoring_date=b["scoring_date"], simulated_drift=drifted, n_updated=int(b["updated"].sum()))
        stab["actions"] = recommend(stab, history, cfg)
        history.append(stab)
        weekly.append(stab)
        preds_all.append(pred)
    preds = pd.concat(preds_all, ignore_index=True)
    actuals = release_actuals(batches)
    releases = {}
    for label, cut in (("early release", date.fromisoformat(start) + timedelta(weeks=n_weeks + 1)),
                       ("full release", date.fromisoformat(start) + timedelta(weeks=n_weeks + 8))):
        part = actuals[pd.to_datetime(actuals["sale_date"]) <= pd.Timestamp(cut)]
        releases[label] = {"as_of": cut.isoformat(), "n_prices": int(len(part)),
                           "performance": performance_by_batch(preds, part, cfg) if len(part) else []}
        if lake_dir and len(part):
            write_actuals(part, lake_dir, cut.isoformat())
    for rel in releases.values():
        for row in rel["performance"]:
            row["actions"] = [cfg["actions"]["performance_alert"]] if row["status"] == "alert" else []
            if row["status"] == "insufficient":
                row["actions"] = ["Pocos precios cruzados todavía: esperar más ventas antes de decidir."]
            if (row.get("audit_accuracy") is not None and row.get("accuracy_not_reviewed") is not None
                    and row["audit_accuracy"] < row["accuracy_not_reviewed"] - 0.10):
                row["actions"].append(cfg["actions"]["audit_gap"])
    full = latest_prediction_before_sale(preds, actuals)
    rank = {c: i for i, c in enumerate(load_config("data")["class_order"])}
    hit = (full["priceRange"].map(rank) == full["actual"].map(rank)).to_numpy()
    rev, aud = full["needs_review"].astype(bool).to_numpy(), full["audit_sample"].astype(bool).to_numpy()
    pooled = {"matched": int(len(full)), "accuracy_all": float(hit.mean()),
              "accuracy_not_reviewed": float(hit[~rev].mean()), "audit_n": int(aud.sum()),
              "audit_accuracy": float(hit[aud].mean()) if aud.any() else None}
    return {"weekly": weekly, "releases": releases, "pooled_audit": pooled, "n_scored": int(len(preds)), "n_unique_uid": int(preds.uid.nunique()),
            "n_repeated_uid": int(preds.uid.duplicated().sum()), "preds": preds, "actuals": actuals}


def _pct(x) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"


def write_report(res: dict, path, figure_path=None) -> None:
    """Markdown report of a simulation (all figures come from ``res``; nothing is typed by hand)."""
    from pathlib import Path

    lines = ["# Simulación de monitoreo (SIMULADA)", "",
             "> **Todo lo de este informe es simulado.** Los lotes salen de la partición de producción simulada (10% de los datos, que no se usó",
             "> para entrenar ni elegir nada). Una de las semanas lleva una **falla inyectada a propósito**: el tamaño del lote llega en metros",
             "> cuadrados en lugar de pies cuadrados. Los precios reales son las etiquetas verdaderas de esos inmuebles, liberadas con rezago.",
             "> No dice nada sobre deriva real: muestra qué alerta se dispara y qué acción se toma.", "",
             f"Se puntuaron {res['n_scored']} registros de {res['n_unique_uid']} inmuebles distintos; {res['n_repeated_uid']} llegaron de nuevo "
             "como **inmuebles actualizados** (el mismo `uid` en otro lote). Cada predicción se guarda por `uid`, `scoring_date` y `model_version`.", "",
             "## 1. Al puntuar cada lote (PSI y CSI)", "",
             "| Semana | Fecha | ¿Falla inyectada? | Registros | PSI de predicciones | Variables en alerta | Sobre el umbral JS | Alertas | Acción |",
             "|---|---|---|---|---|---|---|---|---|"]
    for w in res["weekly"]:
        csi_alert = [k for k, v in w.get("csi", {}).items() if v["status"] == "alert"]
        js_warn = [f"{k} ({v['value']:.3f} > {v['threshold']:.3f})" for k, v in w.get("js", {}).items() if v["status"] != "ok"]
        lines.append(f"| {w['week']} | {w['scoring_date']} | {'**sí (simulada)**' if w['simulated_drift'] else 'no'} | {w['n']} | "
                     f"{w['prediction_psi']['value']:.3f} ({w['prediction_psi']['status']}) | {', '.join(csi_alert) or '-'} | {', '.join(js_warn) or '-'} | "
                     f"{len(w['alerts'])} | {' '.join(w['actions']) or 'ninguna'} |")
    for label, rel in res["releases"].items():
        lines += ["", f"## 2. Cuando llegan los precios: {label} (al {rel['as_of']}, {rel['n_prices']} precios)", "",
                  "Cada precio se cruza con la **última predicción anterior a la venta** del mismo `uid`.", "",
                  "| Lote (scoring) | Cruzados / puntuados | Acierto | QWK | Costo por 1.000 (con auditoría) | Acierto no revisados | Auditoría (n, acierto) | Estado | Acción |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in rel["performance"]:
            lines.append(f"| {r['scoring_date']} | {r['n_matched']} / {r['n_scored']} | {_pct(r['accuracy'])} | "
                         f"{'-' if r['qwk'] is None else f'{r['qwk']:.3f}'} | {r['cost_per_1000']:.0f} | {_pct(r['accuracy_not_reviewed'])} | "
                         f"{r['audit_n']}, {_pct(r['audit_accuracy'])} | {r['status']} | {' '.join(r['actions']) or 'ninguna'} |")
    pa = res["pooled_audit"]
    lines += ["", "## 3. Muestra de auditoría, todos los lotes juntos", "",
              f"Con los {pa['matched']} precios cruzados: acierto global {_pct(pa['accuracy_all'])}; acierto de los no revisados {_pct(pa['accuracy_not_reviewed'])}; "
              f"acierto de la **muestra de auditoría** ({pa['audit_n']} inmuebles al azar entre los no revisados) {_pct(pa['audit_accuracy'])}. "
              "Con tan pocos inmuebles el intervalo es amplio: la muestra sirve para vigilar la tendencia, no para una cifra puntual.", "",
              "## Cómo leerlo", "",
              "- PSI y CSI avisan **al puntuar**, sin esperar el precio: son la señal temprana. En la semana con la falla se disparan; en las demás no.",
              "- Jensen-Shannon es una segunda señal: su umbral sale de lotes del mismo tamaño tomados del entrenamiento. No cambia la acción.",
              "- El desempeño real llega con semanas de rezago y confirma si la falla costó acierto.",
              "- La muestra de auditoría (5% de los no revisados, al azar) mide el acierto de lo que se gestiona con la estimación sin el sesgo de la revisión; "
              "su costo de revisión ya está incluido en el costo por 1.000.",
              "- Los umbrales y las acciones viven en `config/monitoring.yaml`."]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    if figure_path:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        weeks = [w["week"] for w in res["weekly"]]
        colors = ["#c0392b" if w["simulated_drift"] else "#01845C" for w in res["weekly"]]
        axes[0].bar(weeks, [w["prediction_psi"]["value"] for w in res["weekly"]], color=colors)
        axes[0].axhline(0.25, color="gray", ls="--", lw=1)
        axes[0].set_title("PSI de las predicciones por semana (rojo = falla simulada)", fontsize=9)
        axes[0].set_xlabel("semana")
        axes[0].set_xticks(weeks)
        perf = {r["scoring_date"]: r for r in res["releases"]["full release"]["performance"]}
        acc = [perf.get(w["scoring_date"], {}).get("accuracy", np.nan) for w in res["weekly"]]
        axes[1].bar(weeks, acc, color=colors)
        axes[1].axhline(load_config("monitoring")["performance"]["min_accuracy"], color="gray", ls="--", lw=1)
        axes[1].set_title("Acierto por lote cuando llegan los precios", fontsize=9)
        axes[1].set_xlabel("semana")
        axes[1].set_xticks(weeks)
        axes[1].set_ylim(0, 1)
        plt.tight_layout()
        plt.savefig(figure_path, dpi=150)
        plt.close(fig)
