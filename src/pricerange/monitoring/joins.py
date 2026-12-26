"""Cross predictions with real prices when the same ``uid`` can be scored in several batches."""

from __future__ import annotations

import pandas as pd

from pricerange.data import SchemaError


def latest_prediction_before_sale(preds: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """For every real price, the LAST prediction made strictly before the sale date.

    A property can arrive in several weekly batches (it is new, then updated). Only the most recent estimate that
    could still have informed the decision is compared with the price; later scorings are ignored. Predictions are
    identified by ``uid``, ``scoring_date`` and ``model_version``. If two share the date, the higher model version wins.
    Without a ``sale_date`` column the latest prediction of each ``uid`` is used. Sales without a previous prediction
    are dropped here (they count as unmatched in the report).
    """
    for col in ("uid", "priceRange"):
        if col not in actuals.columns:
            raise SchemaError(f"Actuals file is missing column: {col}")
    for col in ("uid", "scoring_date"):
        if col not in preds.columns:
            raise SchemaError(f"Predictions are missing column: {col}")
    p = preds.copy()
    p["_scored"] = pd.to_datetime(p["scoring_date"])
    if "model_version" not in p.columns:
        p["model_version"] = ""
    p = p.sort_values(["uid", "_scored", "model_version"])
    a = actuals.rename(columns={"priceRange": "actual"}).copy()
    if "sale_date" not in a.columns:
        last = p.groupby("uid", as_index=False).tail(1)
        return last.merge(a[["uid", "actual"]], on="uid", how="inner").drop(columns="_scored")
    a["_sale"] = pd.to_datetime(a["sale_date"])
    a = a.sort_values("_sale").drop_duplicates("uid", keep="last")   # one sale per uid: the latest recorded
    pairs = p.merge(a[["uid", "actual", "_sale"]], on="uid", how="inner")
    pairs = pairs[pairs["_scored"] < pairs["_sale"]]
    best = pairs.sort_values(["uid", "_scored", "model_version"]).groupby("uid", as_index=False).tail(1)
    return best.drop(columns=["_scored", "_sale"]).reset_index(drop=True)
