"""Small commands that the DAGs call (``python -m pricerange.pipeline_tools <command>``).

Each one is a plain command, so the DAG does not import project logic and can run in its own environment.

    fetch-batch     put a weekly batch of the SIMULATED production in lake/inbox (stands in for the file that arrives)
    ingest          copy the arrived file to lake/raw/ingest_date=<date>/ (the step BEFORE dbt)
    release-actuals release the real prices known up to a date (they arrive with a lag)
    compare         compare a candidate model with the current one (cross-validation cost and QWK)
    dbt             run dbt (build) on the lake with DuckDB
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from pricerange.config import ROOT
from pricerange.lake import LAKE, write_actuals

DBT_DIR = ROOT / "pipeline" / "dbt"


def fetch_batch(
    week: int,
    lake_dir: Path,
    data: str | None = None,
    drift_week: int | None = 3,
    start: str = "2026-01-05",
    n_weeks: int = 4,
) -> Path:
    """Weekly batch ``week`` (1-based) of the simulated production.

    The batch of ``drift_week`` carries the injected fault and its file name says SIMULATED_DRIFT."""
    from pricerange.data import load_raw, make_partitions
    from pricerange.monitoring.simulation import inject_unit_error, make_weekly_batches

    _, _, sim = make_partitions(load_raw(data))
    batches = make_weekly_batches(sim, n_weeks, start)
    b = batches[week - 1]
    drifted = drift_week is not None and week == drift_week
    df = inject_unit_error(b["batch"]) if drifted else b["batch"]
    path = lake_dir / "inbox" / f"batch_week{week}{'_SIMULATED_DRIFT' if drifted else ''}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"batch week {week} ({b['scoring_date']}) -> {path} ({len(df)} rows{', SIMULATED DRIFT' if drifted else ''})")
    return path


def ingest(source: Path, ingest_date: str, lake_dir: Path) -> Path:
    if not source.exists():
        raise FileNotFoundError(f"Batch file not found: {source}")
    dest = lake_dir / "raw" / f"ingest_date={ingest_date}" / source.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    print(f"ingested {source.name} -> {dest}")
    return dest


def release_actuals(
    as_of: str, lake_dir: Path, data: str | None = None, start: str = "2026-01-05", n_weeks: int = 4
) -> Path | None:
    import pandas as pd

    from pricerange.data import load_raw, make_partitions
    from pricerange.monitoring.simulation import make_weekly_batches
    from pricerange.monitoring.simulation import release_actuals as simulate_release

    _, _, sim = make_partitions(load_raw(data))
    act = simulate_release(make_weekly_batches(sim, n_weeks, start))
    part = act[pd.to_datetime(act["sale_date"]) <= pd.Timestamp(as_of)]
    path = write_actuals(part, lake_dir, as_of)  # an empty release (header only) is valid: no price is known yet
    if part.empty:
        print(f"no prices known up to {as_of}: empty release written -> {path}")
        return path
    print(f"released {len(part)} real prices (sold up to {as_of}) -> {path}")
    return path


def compare_candidate(candidate: Path, champion: Path, out: Path | None = None) -> dict:
    """Compare the candidate model with the current one using the cross-validation figures stored in their metadata."""
    import json

    cand = json.loads((candidate / "metadata.json").read_text())
    cur = json.loads((champion / "metadata.json").read_text())
    res = {
        "candidate_version": cand["version"],
        "champion_version": cur["version"],
        "candidate_cv_cost_per_1000": cand["cv_cost_per_1000"],
        "champion_cv_cost_per_1000": cur["cv_cost_per_1000"],
        "candidate_cv_qwk": cand["cv_metrics"]["qwk"],
        "champion_cv_qwk": cur["cv_metrics"]["qwk"],
    }
    res["candidate_is_cheaper"] = res["candidate_cv_cost_per_1000"] < res["champion_cv_cost_per_1000"]
    print(json.dumps(res, indent=2))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
    return res


def run_dbt(select: str | None, lake_dir: Path, command: str = "build") -> int:
    """Run ``dbt <command>`` from ``pipeline/dbt`` against the lake. Fails (non-zero) when a quality test fails."""
    (lake_dir / "staging").mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "LAKE_DIR": str(lake_dir.resolve())}
    cmd = [sys.executable, "-m", "dbt.cli.main", command, "--project-dir", str(DBT_DIR), "--profiles-dir", str(DBT_DIR)]
    if select:
        cmd += ["--select", select]
    return subprocess.run(cmd, env=env, cwd=ROOT).returncode


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pricerange.pipeline_tools")
    p.add_argument("--lake-dir", default=str(LAKE))
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch-batch")
    f.add_argument("--week", type=int, required=True)
    f.add_argument("--drift-week", type=int, default=3)
    f.add_argument("--data", default=None)
    i = sub.add_parser("ingest")
    i.add_argument("--source", required=True)
    i.add_argument("--ingest-date", required=True)
    r = sub.add_parser("release-actuals")
    r.add_argument("--as-of", required=True)
    r.add_argument("--data", default=None)
    c = sub.add_parser("compare")
    c.add_argument("--candidate", required=True)
    c.add_argument("--champion", default=str(ROOT / "models"))
    c.add_argument("--out", default=None)
    d = sub.add_parser("dbt")
    d.add_argument("--select", default=None)
    d.add_argument("--dbt-command", default="build")
    a = p.parse_args(argv)
    lake = Path(a.lake_dir)
    try:
        if a.command == "fetch-batch":
            fetch_batch(a.week, lake, a.data, a.drift_week)
        elif a.command == "ingest":
            ingest(Path(a.source), a.ingest_date, lake)
        elif a.command == "release-actuals":
            release_actuals(a.as_of, lake, a.data)
        elif a.command == "compare":
            compare_candidate(Path(a.candidate), Path(a.champion), Path(a.out) if a.out else None)
        else:
            return run_dbt(a.select, lake, a.dbt_command)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
