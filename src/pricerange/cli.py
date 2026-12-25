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
    print(f"Model {meta['model']} version {meta['version']} saved. "
          f"CV qwk={cv['qwk']:.4f} accuracy={cv['accuracy']:.4f} within1={cv['within1']:.4f}")
    return 0


def _cmd_predict(args) -> int:
    from pricerange.predict import predict_frame

    try:
        df = pd.read_csv(args.input)
    except pd.errors.EmptyDataError as exc:
        raise SchemaError(f"The input file is empty (no header): {args.input}") from exc
    except pd.errors.ParserError as exc:
        raise SchemaError(f"The input file is not a valid CSV: {args.input} ({exc})") from exc
    out = predict_frame(df, model_dir=args.model_dir, scoring_date=args.scoring_date)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"{len(out)} predictions written to {args.output}")
    return 0


def _cmd_evaluate(args) -> int:
    from pricerange.evaluation.final import evaluate_on_test

    print(json.dumps(evaluate_on_test(args.data, args.model_dir), indent=2))
    return 0


def _cmd_monitor(args) -> int:
    from pricerange.monitoring.run import run_monitor

    report = run_monitor(args.predictions, args.actuals, args.input, args.model_dir, args.output_dir)
    print(json.dumps({k: report[k] for k in ("n", "alerts", "report_path")}, indent=2))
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
    pr.set_defaults(func=_cmd_predict)
    e = sub.add_parser("evaluate", help="metrics on the held-out test partition")
    e.add_argument("--data", default=None)
    e.add_argument("--model-dir", default=None)
    e.set_defaults(func=_cmd_evaluate)
    m = sub.add_parser("monitor", help="PSI, CSI and, if actuals are given, performance")
    m.add_argument("--predictions", required=True)
    m.add_argument("--actuals", default=None)
    m.add_argument("--input", default=None, help="scored input CSV, needed for CSI")
    m.add_argument("--model-dir", default=None)
    m.add_argument("--output-dir", default=None)
    m.set_defaults(func=_cmd_monitor)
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
