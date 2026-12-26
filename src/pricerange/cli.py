"""Command line interface: ``python -m pricerange.cli {train,predict,evaluate,monitor}``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from pricerange.data import SchemaError


def _cmd_train(args) -> int:
    from pricerange.modeling.train import train

    meta = train(args.data, args.model_dir)
    cv = meta["cv_metrics"]
    print(
        f"Model {meta['model']} version {meta['version']} saved. "
        f"CV qwk={cv['qwk']:.4f} accuracy={cv['accuracy']:.4f} within1={cv['within1']:.4f}"
    )
    return 0


def _cmd_predict(args) -> int:
    from pricerange.predict import predict_frame

    try:
        df = pd.read_parquet(args.input) if str(args.input).endswith(".parquet") else pd.read_csv(args.input)
    except pd.errors.EmptyDataError as exc:
        raise SchemaError(f"The input file is empty (no header): {args.input}") from exc
    except pd.errors.ParserError as exc:
        raise SchemaError(f"The input file is not a valid CSV: {args.input} ({exc})") from exc
    if df.empty:
        raise SchemaError(f"The input file has a header but no rows: {args.input}")
    if args.ingest_date:  # the staging table holds every batch: score only the one of this ingest date
        df = df[df["ingest_date"].astype(str) == args.ingest_date].drop(
            columns=["ingest_date", "source_file", "is_simulated"], errors="ignore"
        )
    out = predict_frame(df, model_dir=args.model_dir, scoring_date=args.scoring_date)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"{len(out)} predictions written to {args.output}")
    if args.lake_dir:
        from pricerange.lake import write_predictions

        for path in write_predictions(out, args.lake_dir):
            print(f"partition written: {path}")
    return 0


def _cmd_evaluate(args) -> int:
    from pricerange.evaluation.final import evaluate_on_test

    print(json.dumps(evaluate_on_test(args.data, args.model_dir), indent=2))
    return 0


def _cmd_monitor(args) -> int:
    from pricerange.monitoring.run import run_monitor

    report = run_monitor(
        args.predictions,
        args.actuals,
        args.input,
        args.model_dir,
        args.output_dir,
        lake_dir=args.lake_dir,
        scoring_date=args.scoring_date,
    )
    print(json.dumps({k: report[k] for k in ("n", "alerts", "report_path")}, indent=2))
    return 0


def _cmd_simulate(args) -> int:
    from pricerange.config import ROOT
    from pricerange.data import load_raw, make_partitions
    from pricerange.monitoring.simulation import run_simulation, write_report

    _, _, sim = make_partitions(load_raw(args.data))
    res = run_simulation(sim, model_dir=args.model_dir, lake_dir=args.lake_dir)
    report = Path(args.report) if args.report else ROOT / "reports" / "monitoring_simulation.md"
    write_report(
        res, report, Path(args.figure) if args.figure else ROOT / "reports" / "figures" / "monitoring_simulation.png"
    )
    alerts = {w["scoring_date"]: len(w["alerts"]) for w in res["weekly"]}
    print(json.dumps({"scored": res["n_scored"], "alerts_per_batch": alerts, "report": str(report)}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pricerange")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train from the raw CSV and write the artifact")
    t.add_argument("--data", default=None)
    t.add_argument("--model-dir", default=None)
    t.set_defaults(func=_cmd_train)
    pr = sub.add_parser("predict", help="predict a CSV without priceRange")
    pr.add_argument("--input", required=True)
    pr.add_argument("--output", required=True)
    pr.add_argument("--model-dir", default=None)
    pr.add_argument("--scoring-date", default=None)
    pr.add_argument(
        "--ingest-date", default=None, help="when --input is the staging table: score only this ingest date"
    )
    pr.add_argument("--lake-dir", default=None, help="also write Parquet partitions (scoring_date, model_version) here")
    pr.set_defaults(func=_cmd_predict)
    e = sub.add_parser("evaluate", help="metrics on the held-out test partition")
    e.add_argument("--data", default=None)
    e.add_argument("--model-dir", default=None)
    e.set_defaults(func=_cmd_evaluate)
    m = sub.add_parser("monitor", help="PSI, CSI and, if actuals are given, performance")
    m.add_argument(
        "--predictions", default=None, help="CSV of predictions (omit with --lake-dir to read every partition)"
    )
    m.add_argument("--lake-dir", default=None, help="read all predictions and actuals from this lake")
    m.add_argument(
        "--scoring-date", default=None, help="with --lake-dir: batch to check for PSI and CSI (default: the latest)"
    )
    m.add_argument("--actuals", default=None)
    m.add_argument("--input", default=None, help="scored input CSV, needed for CSI")
    m.add_argument("--model-dir", default=None)
    m.add_argument("--output-dir", default=None)
    m.set_defaults(func=_cmd_monitor)
    sm = sub.add_parser("simulate", help="monitoring simulation on the SIMULATED production partition")
    sm.add_argument("--data", default=None)
    sm.add_argument("--model-dir", default=None)
    sm.add_argument("--lake-dir", default=None)
    sm.add_argument("--report", default=None)
    sm.add_argument("--figure", default=None)
    sm.set_defaults(func=_cmd_simulate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (SchemaError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
