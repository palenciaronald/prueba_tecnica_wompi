"""Synthetic fixtures generated in code. No real data is used or versioned."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pricerange.config import load_config

CITIES = ["austin", "pflugerville", "round rock", "manor"]
HOME_TYPES = ["Single Family", "Condo", "Townhouse"]


def make_synthetic(n: int = 300, seed: int = 0, with_target: bool = True, lot_weight: float = 1 / 20000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    classes = load_config("data")["class_order"]
    beds = rng.integers(1, 6, n)
    baths = np.clip(beds + rng.normal(0, 0.7, n), 1, 8).round(1)
    lot = rng.lognormal(8.8, 0.5, n)
    score = beds * 1.0 + baths * 0.8 + lot * lot_weight + rng.normal(0, 1.0, n)
    ranks = pd.qcut(score, 5, labels=False)
    desc = [
        f"Nice home with {b} bedrooms. Listed at $" + f"{300000 + 50000 * int(r):,}" + " today."
        for b, r in zip(beds, ranks, strict=True)
    ]
    df = pd.DataFrame(
        {
            "uid": np.arange(1000, 1000 + n),
            "city": rng.choice(CITIES, n),
            "description": desc,
            "homeType": rng.choice(HOME_TYPES, n, p=[0.8, 0.1, 0.1]),
            "latitude": 30.2 + rng.normal(0, 0.05, n),
            "longitude": -97.7 + rng.normal(0, 0.05, n),
            "garageSpaces": rng.integers(0, 4, n),
            "hasSpa": rng.random(n) < 0.1,
            "yearBuilt": rng.integers(1950, 2020, n),
            "numOfPatioAndPorchFeatures": rng.integers(0, 4, n),
            "lotSizeSqFt": lot,
            "avgSchoolRating": rng.uniform(2, 10, n).round(1),
            "MedianStudentsPerTeacher": rng.integers(10, 20, n),
            "numOfBathrooms": baths,
            "numOfBedrooms": beds,
        }
    )
    if with_target:
        df["priceRange"] = [classes[int(r)] for r in ranks]
    return df


@pytest.fixture
def synthetic() -> pd.DataFrame:
    return make_synthetic()


@pytest.fixture
def synthetic_no_target() -> pd.DataFrame:
    return make_synthetic(with_target=False)
