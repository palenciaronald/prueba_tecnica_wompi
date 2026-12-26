"""Partitions: 80% development, 10% test and 10% simulated production (FR-116).

``make_split`` is the original stratified 80/20 split of iteration 1 (the 80% is unchanged). The 20% is then
halved, stratified and with the same seed: one half is the test partition (used once, notebook 07) and the
other the simulated production, used only by the DAG, the monitoring and inference. The data has no dates,
so this is not an out-of-time split.
"""

from __future__ import annotations

import numpy as np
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


def make_partitions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(development, test, simulated_production)`` as 80% / 10% / 10%."""
    cfg = load_config("data")
    dev, hold = make_split(df)
    y = hold[cfg["target"]]
    test, sim, _, _ = train_test_split(
        hold, y, test_size=cfg["holdout_split"], stratify=y, random_state=cfg["seed"]
    )
    return dev, test, sim


def make_folds(y: pd.Series) -> list[tuple]:
    """Stratified K-fold indices (positional) over the training partition; identical for all models."""
    from sklearn.model_selection import StratifiedKFold

    cfg = load_config("data")
    skf = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    return list(skf.split(np.zeros(len(y)), y))


def make_search_reserve(dev: pd.DataFrame, reserve_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the development set into a search set and a reserve that the hyperparameter search never sees.

    The reserve is stratified and uses the project seed. It gives an honest comparison between tuned and
    default hyperparameters, which cross-validation on the search set cannot give (the search optimised it).
    """
    cfg = load_config("data")
    y = dev[cfg["target"]]
    search, reserve, _, _ = train_test_split(dev, y, test_size=reserve_size, stratify=y, random_state=cfg["seed"])
    return search.reset_index(drop=True), reserve.reset_index(drop=True)
