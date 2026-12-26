"""Helpers for the web interface. Scoring always goes through ``predict_frame``."""

from __future__ import annotations

from typing import IO

import pandas as pd

from pricerange.predict import predict_frame

RECORD_DEFAULTS = {
    "uid": 1, "city": "austin", "description": "", "homeType": "Single Family", "latitude": 30.28, "longitude": -97.77,
    "garageSpaces": 2, "hasSpa": False, "yearBuilt": 1995, "numOfPatioAndPorchFeatures": 1, "lotSizeSqFt": 8000.0,
    "avgSchoolRating": 6.0, "MedianStudentsPerTeacher": 15, "numOfBathrooms": 2.0, "numOfBedrooms": 3,
}


def score_upload(file: IO | str, model_dir=None) -> pd.DataFrame:
    """Score an uploaded CSV with exactly the same function as the command line."""
    return predict_frame(pd.read_csv(file), model_dir=model_dir)


def score_record(record: dict, model_dir=None) -> pd.DataFrame:
    return predict_frame(pd.DataFrame([record]), model_dir=model_dir)


def known_categories(model_dir=None) -> dict[str, list[str]]:
    """Cities and home types the model has seen (with enough cases), plus ``other`` for anything else.

    The interface offers these in drop-downs: free text invites typos that the model would silently treat as ``other``.
    """
    from pricerange.predict import load_artifact

    model, _ = load_artifact(model_dir)
    fb = model.pipeline["features"]
    return {"city": [*fb.city_levels_, "other"], "homeType": [*fb.home_levels_, "other"]}
