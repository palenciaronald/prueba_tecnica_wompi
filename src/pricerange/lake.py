"""Local data lake that imitates the S3 layout of the target design (``lake/`` is not versioned).

    lake/raw/ingest_date=YYYY-MM-DD/<file>.csv                                 arrival of a batch (before dbt)
    lake/staging/stg_properties.parquet                                         validated rows written by dbt
    lake/predictions/scoring_date=YYYY-MM-DD/model_version=V/predictions.parquet   one partition per scoring and version
    lake/actuals/release_date=YYYY-MM-DD/actuals.csv                            real prices (uid, priceRange, sale_date)
    lake/marts/                                                                 curated tables written by dbt
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pricerange.config import ROOT

LAKE = ROOT / "lake"


def _lake(lake_dir: str | Path | None) -> Path:
    return Path(lake_dir) if lake_dir else LAKE


def raw_path(lake_dir, ingest_date: str, name: str = "batch.csv") -> Path:
    return _lake(lake_dir) / "raw" / f"ingest_date={ingest_date}" / name


def write_raw_batch(df: pd.DataFrame, lake_dir, ingest_date: str, name: str = "batch.csv") -> Path:
    path = raw_path(lake_dir, ingest_date, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def prediction_partition(lake_dir, scoring_date: str, model_version: str) -> Path:
    return _lake(lake_dir) / "predictions" / f"scoring_date={scoring_date}" / f"model_version={model_version}"


def write_predictions(pred: pd.DataFrame, lake_dir=None) -> list[Path]:
    """Write predictions as Parquet, partitioned by scoring date and model version (one file per partition).

    Re-scoring the same date with the same version overwrites that partition (idempotent); a new model version adds a
    new partition and keeps the old one. Requires ``pyarrow`` (group ``pipeline``).
    """
    if pred.empty:
        return []
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Writing Parquet needs pyarrow: run `uv sync --group pipeline`") from exc
    paths = []
    for (sd, mv), g in pred.groupby(["scoring_date", "model_version"]):
        d = prediction_partition(lake_dir, str(sd), str(mv))
        d.mkdir(parents=True, exist_ok=True)
        path = d / "predictions.parquet"
        g.drop(columns=["scoring_date", "model_version"]).to_parquet(path, index=False)
        paths.append(path)
    return paths


def read_predictions(lake_dir=None) -> pd.DataFrame:
    """All prediction partitions as one frame, with ``scoring_date`` and ``model_version`` restored from the path."""
    frames = []
    for f in sorted((_lake(lake_dir) / "predictions").glob("scoring_date=*/model_version=*/predictions.parquet")):
        df = pd.read_parquet(f)
        df["scoring_date"] = f.parents[1].name.split("=", 1)[1]
        df["model_version"] = f.parents[0].name.split("=", 1)[1]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def write_actuals(df: pd.DataFrame, lake_dir, release_date: str) -> Path:
    path = _lake(lake_dir) / "actuals" / f"release_date={release_date}" / "actuals.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def read_actuals(lake_dir=None) -> pd.DataFrame:
    files = sorted((_lake(lake_dir) / "actuals").glob("release_date=*/actuals.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
