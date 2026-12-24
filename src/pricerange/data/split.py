"""Stratified 80/20 split. The 20% test set is only used for the final evaluation."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from pricerange.config import load_config


def make_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(train, test)`` with ``train_test_split(stratify=y, random_state=42)``."""
    cfg = load_config("data")
    y = df[cfg["target"]]
    x_train, x_test, _, _ = train_test_split(
        df, y, test_size=cfg["test_size"], stratify=y, random_state=cfg["seed"]
    )
    return x_train, x_test
