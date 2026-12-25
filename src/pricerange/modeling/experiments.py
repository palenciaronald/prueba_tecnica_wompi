"""Cross-validated feature experiments: the same folds and the same model with and without a feature (set)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricerange.evaluation.metrics import accuracy, mean_rank_error, qwk
from pricerange.features import FeatureBuilder
from pricerange.modeling.registry import _lgbm_reg


def cv_features(X: pd.DataFrame, y, folds, groups=None, drop=None) -> pd.DataFrame:
    """Per-fold QWK, accuracy and mean rank error of a rounded LightGBM regression (library defaults).

    Features are fitted inside each training fold; neighbour features exclude each training row itself.
    """
    y = np.asarray(y)
    rows = []
    for i, (tr, va) in enumerate(folds):
        fb = FeatureBuilder(text="none", groups=None if groups is None else tuple(groups), drop=drop)
        xtr = fb.fit_transform(X.iloc[tr], y[tr])
        xva = fb.transform(X.iloc[va])
        model = _lgbm_reg().fit(xtr, y[tr].astype(float))
        pred = np.clip(np.rint(model.predict(xva)), 0, 4).astype(int)
        rows.append({"fold": i, "qwk": qwk(y[va], pred), "accuracy": accuracy(y[va], pred),
                     "mean_rank_error": mean_rank_error(y[va], pred), "n_features": xtr.shape[1]})
    return pd.DataFrame(rows)


def compare_to_reference(results: dict[str, pd.DataFrame], reference: str) -> pd.DataFrame:
    """Mean metrics per configuration and the paired change against ``reference`` (same folds).

    ``supera_variacion`` is True when the mean change in QWK is larger, in absolute value, than the standard
    deviation of the reference QWK across folds (the criterion of FR-107).
    """
    ref = results[reference]
    ref_std = float(ref["qwk"].std(ddof=1))
    rows = []
    for name, r in results.items():
        d = r["qwk"].to_numpy() - ref["qwk"].to_numpy()
        rows.append({
            "configuracion": name, "variables": int(r["n_features"].iloc[0]), "qwk": r["qwk"].mean(),
            "qwk_std_folds": r["qwk"].std(ddof=1), "acierto": r["accuracy"].mean(),
            "error_medio_rangos": r["mean_rank_error"].mean(), "delta_qwk": d.mean(),
            "delta_std": d.std(ddof=1) if name != reference else 0.0,
            "supera_variacion": bool(abs(d.mean()) > ref_std) if name != reference else False,
        })
    return pd.DataFrame(rows)
