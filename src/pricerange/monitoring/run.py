"""Monitoring run: PSI of predictions, CSI of inputs and, when prices arrive, lagged performance."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from pricerange.config import ROOT, load_config
from pricerange.data import SchemaError
from pricerange.evaluation.metrics import accuracy, mean_rank_error, qwk, within_one
from pricerange.monitoring.drift import csi, prediction_psi
from pricerange.predict import load_artifact


def _level(value: float, warn: float, alert: float) -> str:
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


def performance_by_batch(preds: pd.DataFrame, actuals: pd.DataFrame, cfg: dict) -> list[dict]:
    """Join predictions with actuals by ``uid`` and report metrics per ``scoring_date``."""
    classes = load_config("data")["class_order"]
    rank = {c: i for i, c in enumerate(classes)}
    for col in ("uid", "priceRange"):
        if col not in actuals.columns:
            raise SchemaError(f"Actuals file is missing column: {col}")
    a = actuals[["uid", "priceRange"]].rename(columns={"priceRange": "actual"})
    j = preds.merge(a, on="uid", how="inner")
    out = []
    for sd, g in j.groupby("scoring_date"):
        y, p = g["actual"].map(rank), g["priceRange"].map(rank)
        row = {"scoring_date": str(sd), "n_matched": int(len(g)), "n_scored": int((preds.scoring_date == sd).sum()),
               "accuracy": accuracy(y, p), "within1": within_one(y, p), "mean_rank_error": mean_rank_error(y, p),
               "qwk": qwk(y, p) if y.nunique() > 1 else None}
        thr = cfg["performance"]
        row["status"] = ("alert" if (row["accuracy"] < thr["min_accuracy"]
                                     or (row["qwk"] is not None and row["qwk"] < thr["min_qwk"])) else "ok")
        out.append(row)
    return out


def run_monitor(predictions: str | Path, actuals: str | Path | None = None, input_csv: str | Path | None = None,
                model_dir: str | Path | None = None, output_dir: str | Path | None = None) -> dict:
    cfg = load_config("monitoring")
    _, meta = load_artifact(model_dir)
    ref = meta["reference_distributions"]
    preds = pd.read_csv(predictions)
    classes = load_config("data")["class_order"]
    pred_idx = preds["priceRange"].map({c: i for i, c in enumerate(classes)}).dropna().astype(int)
    report: dict = {"run_date": str(date.today()), "model_version": meta["version"], "n": int(len(preds)),
                    "alerts": [], "notes": []}
    if len(preds) < cfg["min_batch_size"]:
        report["notes"].append(f"Batch smaller than {cfg['min_batch_size']}: stability indices are unreliable.")
    p = prediction_psi(pred_idx.to_numpy(), ref)
    report["prediction_psi"] = {"value": p, "status": _level(p, cfg["psi_warn"], cfg["psi_alert"])}
    if report["prediction_psi"]["status"] != "ok":
        report["alerts"].append(f"prediction PSI {p:.3f} ({report['prediction_psi']['status']})")
    if input_csv:
        scored = pd.read_csv(input_csv)
        c = csi(scored, ref)
        report["csi"] = {k: {"value": v, "status": _level(v, cfg["csi_warn"], cfg["csi_alert"])} for k, v in c.items()}
        for k, v in report["csi"].items():
            if v["status"] != "ok":
                report["alerts"].append(f"CSI {k} {v['value']:.3f} ({v['status']})")
    else:
        report["notes"].append("No input CSV given: CSI not computed.")
    if actuals:
        perf = performance_by_batch(preds, pd.read_csv(actuals), cfg)
        report["performance"] = perf
        for row in perf:
            if row["status"] == "alert":
                report["alerts"].append(f"performance {row['scoring_date']}: accuracy {row['accuracy']:.3f}")
    out_dir = Path(output_dir) if output_dir else ROOT / "reports" / "monitoring"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{date.today()}.json"
    report["report_path"] = str(path)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
