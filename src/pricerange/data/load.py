"""Loading and schema validation of raw property data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pricerange.config import ROOT, load_config


class SchemaError(ValueError):
    """Raised when an input frame does not match the expected schema."""


NUMERIC = [
    "latitude",
    "longitude",
    "garageSpaces",
    "yearBuilt",
    "numOfPatioAndPorchFeatures",
    "lotSizeSqFt",
    "avgSchoolRating",
    "MedianStudentsPerTeacher",
    "numOfBathrooms",
    "numOfBedrooms",
]


def validate_frame(df: pd.DataFrame, with_target: bool = False) -> pd.DataFrame:
    """Validate columns, ``uid`` and dtypes. Returns the frame or raises ``SchemaError``."""
    cfg = load_config("data")
    required = list(cfg["required_columns"])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing required columns: {', '.join(missing)}")
    if with_target:
        target = cfg["target"]
        if target not in df.columns:
            raise SchemaError(f"Missing target column: {target}")
        bad = set(df[target].dropna().unique()) - set(cfg["class_order"])
        if bad or df[target].isna().any():
            raise SchemaError(f"Invalid or null values in {target}: {sorted(map(str, bad))}")
    uid = cfg["id_column"]
    if df[uid].isna().any():
        raise SchemaError(f"Null values in {uid}")
    if df[uid].duplicated().any():
        raise SchemaError(f"Duplicated values in {uid}")
    for col in NUMERIC:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_numeric(df[col])
            except (ValueError, TypeError) as exc:
                raise SchemaError(f"Column {col} must be numeric") from exc
    return df


def load_raw(path: str | Path | None = None, with_target: bool = True) -> pd.DataFrame:
    """Read a CSV and validate it."""
    cfg = load_config("data")
    path = Path(path) if path else ROOT / cfg["raw_path"]
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    return validate_frame(pd.read_csv(path), with_target=with_target)
