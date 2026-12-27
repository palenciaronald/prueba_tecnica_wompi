"""Build the SYNTHETIC files in app/archivos_prueba/ used to try the app.

No row is a real property: location and house attributes are sampled from different records, coordinates and lot size
get noise and descriptions come from a template. The "real" prices are drawn from the model's own probabilities, so they only show how the screen works and
say nothing about performance.

Run: uv run python scripts/make_demo_files.py   (needs data/raw/, which is not versioned)
"""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from pricerange.config import load_config
from pricerange.monitoring.simulation import inject_unit_error
from pricerange.predict import load_artifact, predict_frame

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "archivos_prueba"
N, SEED, SCORING = 250, 42, date(2026, 12, 27)


def synthetic_lot(data: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    columns = load_config("data")["required_columns"]
    location = ["city", "latitude", "longitude", "avgSchoolRating", "MedianStudentsPerTeacher"]
    house = [c for c in columns if c not in (*location, "uid", "description")]
    out = pd.concat([data[block].iloc[rng.integers(0, len(data), N)].reset_index(drop=True)
                     for block in (location, house)], axis=1)
    for c in ("latitude", "longitude"):
        out[c] = (out[c] + rng.normal(0, 0.005, N)).round(6)
    out["lotSizeSqFt"] = (out["lotSizeSqFt"] * rng.uniform(0.9, 1.1, N)).round()
    out["uid"] = np.arange(900001, 900001 + N)
    out["description"] = [
        f"Synthetic listing. {r.homeType} in {r.city} with {r.numOfBedrooms} bedrooms and {r.numOfBathrooms:g} bathrooms, "
        f"built in {r.yearBuilt}." for r in out.itertuples()
    ]
    return out[columns]


def main() -> None:
    cfg = load_config("data")
    data = pd.read_csv(ROOT / cfg["raw_path"])
    rng = np.random.default_rng(SEED)
    lot = synthetic_lot(data, rng)
    model, meta = load_artifact()
    pred = predict_frame(lot, scoring_date=SCORING.isoformat(), artifact=(model, meta))
    proba = pred[[f"p_{k}" for k in range(len(cfg["class_order"]))]].to_numpy()
    price = [rng.choice(cfg["class_order"], p=p / p.sum()) for p in proba]
    sold = [(SCORING + timedelta(days=int(d))).isoformat() for d in rng.integers(14, 43, N)]

    OUT.mkdir(parents=True, exist_ok=True)
    lot.to_csv(OUT / "1_lote_normal.csv", index=False)
    inject_unit_error(lot).round({"lotSizeSqFt": 1}).to_csv(OUT / "2_lote_con_falla_m2.csv", index=False)
    pd.DataFrame({"uid": lot.uid, cfg["target"]: price, "sale_date": sold}).to_csv(
        OUT / "3_precios_simulados.csv", index=False)
    print("ok")


if __name__ == "__main__":
    main()
