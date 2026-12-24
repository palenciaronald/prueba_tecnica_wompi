"""Feature engineering as a scikit-learn transformer.

Everything that learns from data (category grouping, clipping bounds, medians, geographic
clusters, TF-IDF and SVD) is fitted in ``fit`` so that, inside a Pipeline, it only sees the
training fold. Price amounts in ``description`` are masked before any text feature is built.
"""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from pricerange.config import load_config
from pricerange.data.masking import mask_prices

PREDICTOR_EXCLUDE = ("uid", "priceRange")

BASE_NUMERIC = [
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

# Keyword flags built from the (masked) description.
KEYWORDS = {
    "kw_pool": r"\bpool\b",
    "kw_view": r"\bviews?\b",
    "kw_remodel": r"remodel|renovat|updated",
    "kw_investor": r"investor|fixer|as-is|needs? (?:tlc|work)",
    "kw_luxury": r"luxury|custom|gourmet|estate",
    "kw_water": r"\blake|\bcreek|golf|greenbelt|preserve",
    "kw_new": r"new construction|newly built|brand new",
    "kw_priceamt": r"priceamt",
}

TextMode = Literal["none", "svd"]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Raw property frame -> numeric feature frame.

    Parameters
    ----------
    text : "none" or "svd". "svd" adds TF-IDF followed by TruncatedSVD of the masked text.
    groups : feature groups to include (used for ablations).
    """

    ALL_GROUPS = ("base", "ratios", "geo", "categories", "signals")

    def __init__(self, text: TextMode = "none", groups: tuple[str, ...] = ALL_GROUPS, seed: int = 42):
        self.text = text
        self.groups = groups
        self.seed = seed

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y=None) -> FeatureBuilder:
        cfg = load_config("model")
        fc, tc = cfg["features"], cfg["text"]
        self.ref_year_ = fc["reference_year"]
        self.center_ = tuple(fc["city_center"])
        q_lo, q_hi = fc["clip_quantiles"]
        num = X[BASE_NUMERIC].apply(pd.to_numeric, errors="coerce")
        self.medians_ = num.median()
        self.bounds_ = {c: (num[c].quantile(q_lo), num[c].quantile(q_hi)) for c in BASE_NUMERIC}
        self.city_levels_ = self._levels(X["city"], fc["min_category_count"])
        self.home_levels_ = self._levels(X["homeType"], fc["min_category_count"])
        if "geo" in self.groups:
            xy = self._xy(num.fillna(self.medians_))
            self.kmeans_ = KMeans(n_clusters=fc["geo_clusters"], n_init=5, random_state=self.seed).fit(xy)
        if self.text == "svd":
            masked = mask_prices(X["description"])
            self.tfidf_ = TfidfVectorizer(
                max_features=tc["tfidf_max_features"], ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                stop_words="english",
            )
            mat = self.tfidf_.fit_transform(masked)
            self.svd_ = TruncatedSVD(tc["svd_components"], random_state=self.seed).fit(mat)
        self.feature_names_ = list(self._transform(X.head(5)).columns)
        return self

    # ------------------------------------------------------------ transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._transform(X)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _levels(s: pd.Series, min_count: int) -> list[str]:
        vc = s.fillna("missing").astype(str).value_counts()
        return sorted(vc[vc >= min_count].index)

    @staticmethod
    def _xy(num: pd.DataFrame) -> np.ndarray:
        # Approximate kilometres around Austin (1 deg lat ~ 111 km; lon scaled by cos(lat)).
        return np.column_stack([num["latitude"] * 111.0, num["longitude"] * 111.0 * np.cos(np.radians(30.3))])

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = X[BASE_NUMERIC].apply(pd.to_numeric, errors="coerce").fillna(self.medians_)
        num = raw.copy()
        for c, (lo, hi) in self.bounds_.items():
            num[c] = num[c].clip(lo, hi)
        out: dict[str, pd.Series | np.ndarray] = {}
        idx = X.index
        if "base" in self.groups:
            for c in BASE_NUMERIC:
                out[c] = num[c]
            out["log_lot"] = np.log1p(num["lotSizeSqFt"])
            out["hasSpa"] = X["hasSpa"].astype(float).fillna(0.0)
            out["home_age"] = self.ref_year_ - num["yearBuilt"]
        if "ratios" in self.groups:
            beds = num["numOfBedrooms"].clip(lower=1)
            out["bath_per_bed"] = num["numOfBathrooms"] / beds
            out["rooms_total"] = num["numOfBathrooms"] + num["numOfBedrooms"]
            out["lot_per_bed"] = np.log1p(num["lotSizeSqFt"]) - np.log(beds)
            out["school_x_bath"] = num["avgSchoolRating"] * num["numOfBathrooms"]
            out["features_total"] = num["garageSpaces"] + num["numOfPatioAndPorchFeatures"] + X["hasSpa"].astype(float)
        if "geo" in self.groups:
            xy = self._xy(num)
            cx = self._xy(pd.DataFrame({"latitude": [self.center_[0]], "longitude": [self.center_[1]]}))[0]
            d = np.sqrt((xy[:, 0] - cx[0]) ** 2 + (xy[:, 1] - cx[1]) ** 2)
            out["dist_center_km"] = d
            out["geo_rot1"] = xy[:, 0] + xy[:, 1]
            out["geo_rot2"] = xy[:, 0] - xy[:, 1]
            cl = self.kmeans_.predict(xy)
            dist_c = self.kmeans_.transform(xy)
            out["geo_nearest_km"] = dist_c.min(axis=1)
            for k in range(self.kmeans_.n_clusters):
                out[f"geo_cl_{k}"] = (cl == k).astype(float)
        if "categories" in self.groups:
            city = X["city"].fillna("missing").astype(str)
            home = X["homeType"].fillna("missing").astype(str)
            for lv in self.city_levels_:
                out[f"city_{re.sub(r'[^a-z0-9]+', '_', lv.lower())}"] = (city == lv).astype(float)
            out["city_other"] = (~city.isin(self.city_levels_)).astype(float)
            for lv in self.home_levels_:
                out[f"home_{re.sub(r'[^a-z0-9]+', '_', lv.lower())}"] = (home == lv).astype(float)
            out["home_other"] = (~home.isin(self.home_levels_)).astype(float)
        masked = mask_prices(X["description"]) if ("signals" in self.groups or self.text == "svd") else None
        if "signals" in self.groups:
            out["desc_len"] = masked.str.len().astype(float)
            out["desc_words"] = masked.str.split().str.len().astype(float)
            out["desc_empty"] = (masked.str.len() == 0).astype(float)
            for name, pat in KEYWORDS.items():
                out[name] = masked.str.contains(pat, case=False, regex=True).astype(float)
        if self.text == "svd":
            comp = self.svd_.transform(self.tfidf_.transform(masked))
            for i in range(comp.shape[1]):
                out[f"txt_svd_{i}"] = comp[:, i]
        return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in out.items()}, index=idx)
