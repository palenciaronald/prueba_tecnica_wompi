"""Loading and schema validation of raw property data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pricerange.config import ROOT, load_config


class SchemaError(ValueError):
    """Raised when an input frame does not match the expected schema."""


NUMERIC: list[str] = list(load_config("data")["numeric_columns"])


_BOOLEANS = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}


def _check_boolean(df: pd.DataFrame, col: str) -> pd.Series:
    """Boolean columns accept true/false or 0/1, with nulls; anything else is a schema error.

    Returns the column ready for the features: a blank cell turns a boolean column into text or objects.
    """
    s = df[col]
    if pd.api.types.is_bool_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s) and set(s.dropna().unique()) <= {0, 1}:
        return s
    mapped = s.map(lambda v: _BOOLEANS.get(str(v).strip().lower()), na_action="ignore")
    if mapped.notna().equals(s.notna()):
        return mapped
    bad = sorted(map(str, set(s[mapped.isna()].dropna().unique())))[:5]
    raise SchemaError(f"Column {col} must be boolean (true/false or 0/1); found {', '.join(bad)}")


def impossible_values(df: pd.DataFrame) -> dict[str, int]:
    """Count, per column, the values outside ``impossible_ranges`` in ``config/data.yaml`` (nulls are not counted)."""
    out = {}
    for col, (lo, hi) in load_config("data")["impossible_ranges"].items():
        if col in df.columns:
            v = pd.to_numeric(df[col], errors="coerce")
            n = int(((v < lo) | (v > hi)).sum())
            if n:
                out[col] = n
    return out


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
    for col in cfg["boolean_columns"]:
        values = _check_boolean(df, col)
        if values is not df[col] and not values.equals(df[col]):
            df = df.assign(**{col: values})
    bad = impossible_values(df)
    if bad:
        raise SchemaError("Impossible values: " + ", ".join(f"{c} ({n} rows)" for c, n in bad.items()))
    return df


def load_raw(path: str | Path | None = None, with_target: bool = True) -> pd.DataFrame:
    """Read a CSV and validate it."""
    cfg = load_config("data")
    path = Path(path) if path else ROOT / cfg["raw_path"]
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise SchemaError(f"The file is empty (no header): {path}") from exc
    except pd.errors.ParserError as exc:
        raise SchemaError(f"The file is not a valid CSV: {path} ({exc})") from exc
    return validate_frame(frame, with_target=with_target)
