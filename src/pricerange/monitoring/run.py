"""Monitoring run: PSI of predictions, CSI of inputs and, when prices arrive, lagged performance."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from pricerange.config import ROOT, load_config
from pricerange.data import SchemaError
from pricerange.evaluation.metrics import accuracy, mean_rank_error, qwk, within_one
from pricerange.monitoring.drift import csi, js_table, prediction_psi
from pricerange.monitoring.joins import latest_prediction_before_sale
from pricerange.predict import load_artifact


def _level(value: float, warn: float, alert: float) -> str:
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


def performance_by_batch(preds: pd.DataFrame, actuals: pd.DataFrame, cfg: dict) -> list[dict]:
    """Cross predictions with real prices (latest prediction BEFORE the sale) and report metrics per ``scoring_date``.

    Besides accuracy, within-one and QWK it reports the realised cost of the review policy (audit sample included), the
    accuracy of the not-reviewed group and, on the audit sample, an estimate free of review bias.
    """
    from pricerange.decision.cost import item_costs

    classes = load_config("data")["class_order"]
    rank = {c: i for i, c in enumerate(classes)}
    biz = load_config("business")
    j = latest_prediction_before_sale(preds, actuals)
    out = []
    for sd, g in j.groupby("scoring_date"):
        y, p = g["actual"].map(rank).to_numpy(), g["priceRange"].map(rank).to_numpy()
        reviewed = g["needs_review"].astype(bool).to_numpy() if "needs_review" in g else np.zeros(len(g), bool)
        audit = g["audit_sample"].astype(bool).to_numpy() if "audit_sample" in g else np.zeros(len(g), bool)
        n_scored = int((preds.scoring_date == sd).sum())
        row = {
            "scoring_date": str(sd),
            "n_matched": int(len(g)),
            "n_scored": n_scored,
            "accuracy": accuracy(y, p),
            "within1": within_one(y, p),
            "mean_rank_error": mean_rank_error(y, p),
            "qwk": qwk(y, p) if len(set(y)) > 1 else None,
        }
        row["cost_per_1000"] = float(item_costs(y, p, reviewed, biz, extra_review=audit).mean() * biz["per"])
        kept = ~reviewed
        row["accuracy_not_reviewed"] = accuracy(y[kept], p[kept]) if kept.any() else None
        row["audit_n"] = int(audit.sum())
        thr = cfg["performance"]
        row["audit_accuracy"] = accuracy(y[audit], p[audit]) if audit.sum() >= thr["min_audit_n"] else None
        low = row["accuracy"] < thr["min_accuracy"] or (row["qwk"] is not None and row["qwk"] < thr["min_qwk"])
        row["status"] = "insufficient" if len(g) < thr["min_matched"] else ("alert" if low else "ok")
        out.append(row)
    return out


def batch_stability(preds: pd.DataFrame, scored_input: pd.DataFrame | None, meta: dict, cfg: dict) -> dict:
    """PSI of the predicted ranks and CSI of the input variables of ONE batch against the training reference."""
    ref = meta["reference_distributions"]
    classes = load_config("data")["class_order"]
    pred_idx = preds["priceRange"].map({c: i for i, c in enumerate(classes)}).dropna().astype(int)
    report: dict = {"n": int(len(preds)), "alerts": [], "notes": []}
    if len(preds) < cfg["min_batch_size"]:
        report["notes"].append(f"Batch smaller than {cfg['min_batch_size']}: stability indices are unreliable.")
    p = prediction_psi(pred_idx.to_numpy(), ref)
    report["prediction_psi"] = {"value": p, "status": _level(p, cfg["psi_warn"], cfg["psi_alert"])}
    if report["prediction_psi"]["status"] != "ok":
        report["alerts"].append(f"prediction PSI {p:.3f} ({report['prediction_psi']['status']})")
    if scored_input is not None:
        c = csi(scored_input, ref)
        report["csi"] = {k: {"value": v, "status": _level(v, cfg["csi_warn"], cfg["csi_alert"])} for k, v in c.items()}
        for k, v in report["csi"].items():
            if v["status"] != "ok":
                report["alerts"].append(f"CSI {k} {v['value']:.3f} ({v['status']})")
    else:
        report["notes"].append("No input CSV given: CSI not computed.")
    report["js"] = js_table(scored_input, pred_idx.to_numpy(), ref, cfg["js"])
    return report


def recommend(stability: dict, history: list[dict], cfg: dict) -> list[str]:
    """Actions for one batch given its stability report and the previous reports."""
    act = cfg["actions"]
    out = []
    statuses = [stability.get("prediction_psi", {}).get("status")] + [
        v["status"] for v in stability.get("csi", {}).values()
    ]
    if "alert" in statuses:
        out.append(act["stability_alert"])
        if history and history[-1].get("alerts"):
            out.append(act["stability_alert_repeated"])
    elif "warn" in statuses:
        out.append(act["prediction_psi_warn"])
    return out


def run_monitor(
    predictions: str | Path | None = None,
    actuals: str | Path | None = None,
    input_csv: str | Path | None = None,
    model_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    lake_dir: str | Path | None = None,
    scoring_date: str | None = None,
) -> dict:
    """Monitor one batch (``predictions`` CSV) or the whole lake (every partition and every release of prices)."""
    cfg = load_config("monitoring")
    _, meta = load_artifact(model_dir)
    day = None
    if lake_dir:
        from pricerange.lake import read_actuals, read_predictions

        preds_all = read_predictions(lake_dir)
        actuals_df = read_actuals(lake_dir)
        if not len(preds_all):
            raise SchemaError(f"No predictions found in {lake_dir}")
        day = scoring_date or str(preds_all.scoring_date.max())
        preds_batch = preds_all[preds_all.scoring_date.astype(str) == day]
        if input_csv is None:  # the raw files of that ingest date are the scored input (used for CSI)
            files = sorted((Path(lake_dir) / "raw" / f"ingest_date={day}").glob("*.csv"))
            scored = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None
    else:
        if predictions is None:
            raise SchemaError("Give --predictions or --lake-dir")
        preds_all = preds_batch = pd.read_csv(predictions)
        actuals_df = pd.read_csv(actuals) if actuals else pd.DataFrame()
    if input_csv:
        scored = pd.read_csv(input_csv)
    elif not lake_dir:
        scored = None
    report = {
        "run_date": str(date.today()),
        "model_version": meta["version"],
        **batch_stability(preds_batch, scored, meta, cfg),
    }
    report["actions"] = recommend(report, [], cfg)
    if len(actuals_df):
        perf = performance_by_batch(preds_all, actuals_df, cfg)
        report["performance"] = perf
        for row in perf:
            if row["status"] == "alert":
                report["alerts"].append(f"performance {row['scoring_date']}: accuracy {row['accuracy']:.3f}")
    out_dir = Path(output_dir) if output_dir else ROOT / "reports" / "monitoring"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{day if lake_dir else date.today()}.json"
    report["report_path"] = str(path)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
