"""Population stability: PSI of predictions and CSI of input variables against training references."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricerange.config import load_config

NUMERIC_COLS: list[str] = list(load_config("data")["numeric_columns"])
CATEGORICAL_COLS: list[str] = list(load_config("data")["categorical_columns"])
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


def _actual_props(s: pd.Series, ref: dict) -> np.ndarray:
    """Shares of a batch column over the bins or levels of its reference."""
    if ref["type"] == "numeric":
        return _bin_props(s, ref["edges"])
    s = s.astype(str)
    act = [float((s == lv).mean()) for lv in ref["levels"]]
    act.append(float(1 - sum(act)))
    return np.clip(np.array(act), 0.0, None)


def csi(df: pd.DataFrame, reference: dict) -> dict[str, float]:
    """Characteristic stability index per input variable."""
    return {c: psi(ref["props"], _actual_props(df[c], ref)) for c, ref in reference["features"].items()}


def js_divergence(p, q) -> np.ndarray | float:
    """Jensen-Shannon divergence in bits (0 = identical, 1 = no overlap). ``q`` may hold one vector per row."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum(axis=-1, keepdims=True)
    q = q / q.sum(axis=-1, keepdims=True)
    m = (p + q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_p = np.where(p > 0, p * np.log2(p / m), 0.0).sum(axis=-1)
        kl_q = np.where(q > 0, q * np.log2(q / m), 0.0).sum(axis=-1)
    out = np.clip((kl_p + kl_q) / 2, 0.0, 1.0)
    return float(out) if out.ndim == 0 else out


def js_threshold(props, n: int, quantile: float, n_sim: int, seed: int) -> float:
    """Divergence that batches of ``n`` rows drawn from the reference itself exceed only by chance."""
    p = np.asarray(props, dtype=float)
    p = p / p.sum()
    draws = np.random.default_rng(seed).multinomial(n, p, size=n_sim) / n
    return float(np.quantile(js_divergence(p, draws), quantile))


def js_table(df: pd.DataFrame | None, pred_classes: np.ndarray, reference: dict, cfg: dict) -> dict[str, dict]:
    """Jensen-Shannon divergence of the predictions and each input variable, with its noise threshold.

    The family error is split across the variables compared (Bonferroni).
    """
    classes = len(reference["prediction"]["props"])
    pred_props = np.bincount(np.asarray(pred_classes, dtype=int), minlength=classes) / max(len(pred_classes), 1)
    items = [("predicción", reference["prediction"]["props"], pred_props, len(pred_classes))]
    if df is not None:
        for c, ref in reference["features"].items():
            n = int(df[c].notna().sum()) if ref["type"] == "numeric" else len(df)
            items.append((c, ref["props"], _actual_props(df[c], ref), n))
    quantile = 1 - cfg["family_alpha"] / len(items)
    out = {}
    for name, expected, actual, n in items:
        if n == 0:
            continue
        value = js_divergence(expected, actual)
        limit = js_threshold(expected, n, quantile, cfg["n_sim"], cfg["seed"])
        out[name] = {"value": value, "threshold": limit, "status": "warn" if value > limit else "ok"}
    return out


def prediction_psi(pred_classes: np.ndarray, reference: dict) -> float:
    act = np.bincount(np.asarray(pred_classes, dtype=int), minlength=5) / max(len(pred_classes), 1)
    return psi(reference["prediction"]["props"], act)
