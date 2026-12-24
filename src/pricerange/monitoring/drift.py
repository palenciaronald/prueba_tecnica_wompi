"""Population stability: PSI of predictions and CSI of input variables against training references."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricerange.config import load_config

NUMERIC_COLS = [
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
CATEGORICAL_COLS = ["city", "homeType", "hasSpa"]
EPS = 1e-4


def psi(expected, actual) -> float:
    """Population stability index between two proportion vectors."""
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def _numeric_edges(s: pd.Series, bins: int) -> list[float]:
    edges = np.unique(np.quantile(s.dropna(), np.linspace(0, 1, bins + 1)))
    return [float(x) for x in edges]


def _bin_props(s: pd.Series, edges: list[float]) -> np.ndarray:
    inner = np.array(edges[1:-1])
    idx = np.searchsorted(inner, s.dropna().to_numpy(), side="right")
    counts = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    return counts / max(counts.sum(), 1.0)


def build_reference(df: pd.DataFrame, proba: np.ndarray) -> dict:
    """Reference distributions from the training data and its out-of-fold predictions."""
    bins = load_config("monitoring")["psi_bins"]
    feats: dict[str, dict] = {}
    for c in NUMERIC_COLS:
        edges = _numeric_edges(df[c], bins)
        feats[c] = {"type": "numeric", "edges": edges, "props": _bin_props(df[c], edges).tolist()}
    for c in CATEGORICAL_COLS:
        vc = df[c].astype(str).value_counts(normalize=True)
        keep = vc[vc >= 0.005]
        levels = sorted(keep.index)
        props = [float(keep[lv]) for lv in levels] + [float(1 - keep.sum())]
        feats[c] = {"type": "categorical", "levels": levels, "props": props}
    pred_props = np.bincount(np.asarray(proba).argmax(axis=1), minlength=5) / len(proba)
    return {"features": feats, "prediction": {"props": pred_props.tolist()}}


def csi(df: pd.DataFrame, reference: dict) -> dict[str, float]:
    """Characteristic stability index per input variable."""
    out = {}
    for c, ref in reference["features"].items():
        if ref["type"] == "numeric":
            act = _bin_props(df[c], ref["edges"])
        else:
            s = df[c].astype(str)
            act = [float((s == lv).mean()) for lv in ref["levels"]]
            act.append(float(1 - sum(act)))
        out[c] = psi(ref["props"], act)
    return out


def prediction_psi(pred_classes: np.ndarray, reference: dict) -> float:
    act = np.bincount(np.asarray(pred_classes, dtype=int), minlength=5) / max(len(pred_classes), 1)
    return psi(reference["prediction"]["props"], act)
