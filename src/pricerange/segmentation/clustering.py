"""Descriptive segmentation of the property population with K-means.

Only structured predictors form the groups. The target, ``uid`` and the free-text description are never read:
``segment_matrix`` selects its columns explicitly, so extra columns in the frame cannot leak into the clustering.
Everything that learns from data (median imputation, home-type levels, robust scaling, centroids) is fitted in
``SegmentationModel.fit``, so inside a cross-validation fold it only sees the training rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import RobustScaler

from pricerange.config import load_config

# Predictors that describe the property and its surroundings (the lot size enters as a logarithm).
NUMERIC = [
    "garageSpaces", "yearBuilt", "numOfPatioAndPorchFeatures", "avgSchoolRating",
    "MedianStudentsPerTeacher", "numOfBathrooms", "numOfBedrooms",
]
GEO = ["latitude", "longitude"]
# Columns that must never reach the clustering.
FORBIDDEN = ("priceRange", "uid", "description", "y")
# `city` is left out: 99% of the properties are in one city, so it carries no information for the groups.
USED_COLUMNS = [*NUMERIC, *GEO, "lotSizeSqFt", "hasSpa", "homeType"]


def _home_levels(s: pd.Series, min_count: int) -> list[str]:
    vc = s.fillna("missing").astype(str).value_counts()
    return sorted(vc[vc >= min_count].index)


def segment_matrix(df: pd.DataFrame, use_geo: bool, medians: pd.Series | None = None,
                   home_levels: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Unscaled numeric matrix for clustering: predictors, ``log_lot``, ``hasSpa`` and grouped home type.

    Returns ``(matrix, medians, home_levels)``; pass the last two back to reuse what was learned on training rows.
    """
    cols = [*NUMERIC, *(GEO if use_geo else []), "lotSizeSqFt"]
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    if medians is None:
        medians = num.median()
    num = num.fillna(medians)
    out = num.drop(columns="lotSizeSqFt").copy()
    out["log_lot"] = np.log1p(num["lotSizeSqFt"])
    out["hasSpa"] = df["hasSpa"].astype(float).fillna(0.0)
    if home_levels is None:
        home_levels = _home_levels(df["homeType"], load_config("model")["features"]["min_category_count"])
    home = df["homeType"].fillna("missing").astype(str)
    for lv in home_levels:
        out[f"home_{lv}"] = (home == lv).astype(float)
    out["home_otro"] = (~home.isin(home_levels)).astype(float)
    return out, medians, home_levels


class SegmentationModel(BaseEstimator):
    """Median imputation, log lot, robust scaling and K-means; ``predict`` assigns new rows to the fitted centroids."""

    def __init__(self, n_clusters: int = 4, use_geo: bool = True, seed: int = 42, n_init: int = 10):
        self.n_clusters = n_clusters
        self.use_geo = use_geo
        self.seed = seed
        self.n_init = n_init

    def fit(self, df: pd.DataFrame, y=None) -> SegmentationModel:
        mat, self.medians_, self.home_levels_ = segment_matrix(df, self.use_geo)
        self.feature_names_ = list(mat.columns)
        self.scaler_ = RobustScaler().fit(mat)
        km = KMeans(self.n_clusters, n_init=self.n_init, random_state=self.seed)
        self.kmeans_ = km.fit(self.scaler_.transform(mat))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        mat, _, _ = segment_matrix(df, self.use_geo, self.medians_, self.home_levels_)
        return self.scaler_.transform(mat[self.feature_names_])

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.kmeans_.predict(self.transform(df))

    @property
    def labels_(self) -> np.ndarray:
        return self.kmeans_.labels_


def _min_share(labels: np.ndarray) -> float:
    return float(np.bincount(labels).min() / len(labels))


def kmeans_sweep(X: np.ndarray, ks, seeds=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9), n_boot: int = 20, seed: int = 42,
                 n_init: int = 10) -> pd.DataFrame:
    """Silhouette, inertia, smallest group and stability for each K.

    Stability is the mean adjusted Rand index (ARI) between solutions from different seeds, and between the
    reference solution and one fitted on a bootstrap resample (then applied to all rows).
    """
    X = np.asarray(X)
    rng = np.random.default_rng(seed)
    rows = []
    for k in ks:
        ref = KMeans(k, n_init=n_init, random_state=seed).fit(X)
        sol = [KMeans(k, n_init=1, random_state=s).fit(X).labels_ for s in seeds]
        ari_seed = [adjusted_rand_score(sol[i], sol[j]) for i in range(len(sol)) for j in range(i + 1, len(sol))]
        ari_boot = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(X), len(X))
            m = KMeans(k, n_init=3, random_state=int(rng.integers(1e9))).fit(X[idx])
            ari_boot.append(adjusted_rand_score(ref.labels_, m.predict(X)))
        rows.append({
            "k": k, "silhouette": float(silhouette_score(X, ref.labels_)), "inertia": float(ref.inertia_),
            "min_size": int(np.bincount(ref.labels_).min()), "min_share": _min_share(ref.labels_),
            "ari_seeds": float(np.mean(ari_seed)), "ari_seeds_min": float(np.min(ari_seed)),
            "ari_boot": float(np.mean(ari_boot)), "ari_boot_min": float(np.min(ari_boot)),
        })
    return pd.DataFrame(rows)


def null_silhouette(X: np.ndarray, ks, seed: int = 42, n_init: int = 5) -> pd.DataFrame:
    """Silhouette of K-means on the same data with every column shuffled independently (no joint structure).

    It is the reference for "how much silhouette does a population without groups get with this preparation".
    """
    X = np.asarray(X)
    rng = np.random.default_rng(seed)
    shuffled = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
    rows = []
    for k in ks:
        lab = KMeans(k, n_init=n_init, random_state=seed).fit_predict(shuffled)
        rows.append({"k": k, "silhouette_null": float(silhouette_score(shuffled, lab))})
    return pd.DataFrame(rows)


def variable_contribution(X: np.ndarray, labels: np.ndarray, names: list[str]) -> pd.Series:
    """Share of the between-group variance that each variable explains (sums to 1), to see what dominates."""
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    between = np.zeros(X.shape[1])
    for g in np.unique(labels):
        m = labels == g
        between += m.sum() * (X[m].mean(axis=0) - mu) ** 2
    return pd.Series(between / between.sum(), index=names).sort_values(ascending=False)


def eta_squared(X: np.ndarray, labels: np.ndarray, names: list[str]) -> pd.Series:
    """Per variable, the share of its own variance explained by the groups (0 = none, 1 = fully separated)."""
    X = np.asarray(X, dtype=float)
    out = {}
    for j, name in enumerate(names):
        tot = ((X[:, j] - X[:, j].mean()) ** 2).sum()
        within = sum(((X[labels == g, j] - X[labels == g, j].mean()) ** 2).sum() for g in np.unique(labels))
        out[name] = float(1 - within / tot) if tot > 0 else 0.0
    return pd.Series(out).sort_values(ascending=False)


def align_labels(reference: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """Permutation ``perm`` such that ``perm[labels]`` best matches ``reference`` (Hungarian on the contingency)."""
    cont = np.zeros((k, k))
    np.add.at(cont, (labels, reference), 1)
    r, c = linear_sum_assignment(-cont)
    perm = np.zeros(k, dtype=int)
    perm[r] = c
    return perm


def profile_segments(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Per group: size, share, medians of the numeric predictors, proportion with spa and home-type mix."""
    d = df.reset_index(drop=True).assign(grupo=np.asarray(labels))
    g = d.groupby("grupo")
    out = pd.DataFrame({"n": g.size(), "share": g.size() / len(d)})
    for c in [*NUMERIC, *GEO, "lotSizeSqFt"]:
        out[f"mediana_{c}"] = g[c].median()
    out["prop_hasSpa"] = g["hasSpa"].mean()
    levels = _home_levels(d["homeType"], load_config("model")["features"]["min_category_count"])
    home = d["homeType"].where(d["homeType"].isin(levels), "otro")
    for lv, col in pd.crosstab(d["grupo"], home, normalize="index").items():
        out[f"prop_{lv}"] = col
    return out


def pca_projection(X: np.ndarray, n_components: int = 2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """First principal components of the scaled matrix and their explained-variance ratios."""
    p = PCA(n_components, random_state=seed).fit(X)
    return p.transform(X), p.explained_variance_ratio_


def grid_majority(x: np.ndarray, y: np.ndarray, labels: np.ndarray, step: float, min_count: int = 20) -> pd.DataFrame:
    """Aggregate to a grid: for each cell with at least ``min_count`` rows, the dominant group and its share.

    Only cell aggregates are returned, never individual rows, so it is safe to plot.
    """
    d = pd.DataFrame({"cx": np.floor(np.asarray(x) / step) * step + step / 2,
                      "cy": np.floor(np.asarray(y) / step) * step + step / 2, "g": np.asarray(labels)})
    cnt = d.groupby(["cx", "cy", "g"]).size().rename("n").reset_index()
    tot = cnt.groupby(["cx", "cy"]).n.transform("sum")
    cnt = cnt.assign(total=tot, share=cnt.n / tot)
    top = cnt.sort_values(["cx", "cy", "n"], ascending=[True, True, False]).drop_duplicates(["cx", "cy"])
    top = top[top.total >= min_count].rename(columns={"g": "majority"})
    return top[["cx", "cy", "majority", "share", "total"]].reset_index(drop=True)


def choose_k(sweep: pd.DataFrame, min_stability: float = 0.8, min_share: float = 0.05, min_k: int = 2) -> int | None:
    """Rule fixed in advance: highest silhouette among the K (at least ``min_k``) whose mean stability (ARI between
    seeds and between bootstrap fits) is at least ``min_stability`` and whose smallest group is at least
    ``min_share`` of the rows. Returns ``None`` when no K qualifies."""
    ok = sweep[(sweep.k >= min_k) & (sweep[["ari_seeds", "ari_boot"]].min(axis=1) >= min_stability)
               & (sweep.min_share >= min_share)]
    return int(ok.loc[ok.silhouette.idxmax(), "k"]) if len(ok) else None


def order_labels(df: pd.DataFrame, labels: np.ndarray, by: str = "avgSchoolRating") -> np.ndarray:
    """Renumber groups so that 0 has the lowest median of ``by`` (K-means ids are arbitrary)."""
    labels = np.asarray(labels)
    med = pd.Series(df[by].to_numpy()).groupby(labels).median().sort_values(kind="stable")
    mapping = {old: new for new, old in enumerate(med.index)}
    return np.array([mapping[g] for g in labels])
