# ruff: noqa: E501
"""Figures shared by notebooks 02 and 07 and ``scripts/make_report_figures.py``. Aggregates only: no row is drawn."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricerange.segmentation.clustering import grid_majority

BLUE, GOLD, GRAY = "#2262ab", "#c9a227", "#9aa0a6"
GROUP_COLORS = ["#2262ab", "#c9a227", "#2a9d8f", "#c0392b", "#8e44ad", "#7f8c8d", "#e67e22", "#16a085"]


def _plt():
    import matplotlib.pyplot as plt

    return plt


def plot_sweep(sweeps: dict[str, pd.DataFrame], nulls: dict[str, pd.DataFrame] | None = None):
    """Silhouette (with the shuffled-columns reference), inertia and stability by K, one line per version."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for (name, sw), color in zip(sweeps.items(), (BLUE, GOLD), strict=False):
        axes[0].plot(sw.k, sw.silhouette, "o-", color=color, label=name)
        if nulls:
            axes[0].plot(nulls[name].k, nulls[name].silhouette_null, "--", color=color, alpha=0.6)
        axes[1].plot(sw.k, sw.inertia / sw.inertia.iloc[0], "o-", color=color, label=name)
        axes[2].plot(sw.k, sw.ari_seeds, "o-", color=color, label=f"{name}: semillas")
        axes[2].plot(sw.k, sw.ari_boot, "s:", color=color, label=f"{name}: remuestreo")
    axes[0].set(title="Silueta (línea punteada: columnas barajadas)", xlabel="K", ylabel="silueta")
    axes[1].set(title="Inercia relativa a K = 2", xlabel="K")
    axes[2].set(title="Estabilidad (ARI)", xlabel="K", ylim=(0, 1.02))
    axes[2].axhline(0.8, color="gray", lw=0.8, ls="--")
    axes[0].legend(fontsize=7)
    axes[2].legend(fontsize=6)
    plt.tight_layout()
    return fig


def plot_projection_and_map(coords: np.ndarray, ratio: np.ndarray, labels: np.ndarray, lat: np.ndarray,
                            lon: np.ndarray, k: int, pca_step: float = 0.5, map_step: float = 0.02):
    """PCA plane and map, both as grids that show the dominant group of each cell (cells with fewer than 15 rows hidden)."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, (x, y), step, title in (
        (axes[0], (coords[:, 0], coords[:, 1]), pca_step, "Plano de componentes principales"),
        (axes[1], (lon, lat), map_step, "Mapa: grupo dominante por celda"),
    ):
        cells = grid_majority(x, y, labels, step, min_count=15)
        ax.scatter(cells.cx, cells.cy, c=[GROUP_COLORS[g] for g in cells.majority], s=np.clip(cells.total, 15, 200) * 0.6,
                   marker="s", alpha=0.85, linewidths=0)
        ax.set_title(title, fontsize=9)
    axes[0].set(xlabel=f"componente 1 ({ratio[0]:.0%})", ylabel=f"componente 2 ({ratio[1]:.0%})")
    axes[1].set(xlabel="longitud", ylabel="latitud")
    handles = [plt.Line2D([], [], marker="s", ls="", color=GROUP_COLORS[g], label=f"grupo {g}") for g in range(k)]
    axes[1].legend(handles=handles, fontsize=7, loc="best")
    plt.tight_layout()
    return fig


def plot_range_by_group(table: pd.DataFrame, title: str = "Distribución del rango de precio por grupo"):
    """Stacked bars: rows are groups, columns the price ranges (proportions)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3))
    shades = ["#9ec5f4", "#6aa3e8", "#3b82d6", "#2262ab", "#12417a"]
    left = np.zeros(len(table))
    short = ["0-250k", "250-350k", "350-450k", "450-650k", "650k+"]
    for col, c, lab in zip(table.columns, shades, short, strict=False):
        ax.barh([f"grupo {g}" for g in table.index], table[col], left=left, color=c, label=lab)
        left += table[col].to_numpy()
    ax.set(xlabel="proporción", title=title)
    ax.invert_yaxis()
    ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    plt.tight_layout()
    return fig


def plot_group_metrics(rep: pd.DataFrame, metrics=(("accuracy", "acierto"), ("qwk", "kappa cuadrático"),
                                                    ("cost", "costo por 1.000"))):
    """Metric with its interval for each group of the global model."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 2.6))
    names = [str(s) for s in rep.segmento]
    yy = np.arange(len(rep))
    for ax, (m, label) in zip(np.atleast_1d(axes), metrics, strict=True):
        ax.errorbar(rep[m], yy, xerr=[rep[m] - rep[f"{m}_lo"], rep[f"{m}_hi"] - rep[m]], fmt="o", color=BLUE, capsize=3)
        ax.set_yticks(yy, names, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(label)
    plt.tight_layout()
    return fig


def plot_paired(diffs: pd.DataFrame, xlabel: str = "diferencia de costo por 1.000 (negativo = más barato)"):
    """Paired difference with its 95% interval; one row per comparison. Columns: ``etiqueta``, ``diff``, ``lo``, ``hi``."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(diffs) + 1.2))
    yy = np.arange(len(diffs))
    colors = [BLUE if h < 0 else GRAY for h in diffs.hi]
    ax.errorbar(diffs["diff"], yy, xerr=[diffs["diff"] - diffs.lo, diffs.hi - diffs["diff"]], fmt="none", ecolor=GRAY, capsize=3)
    ax.scatter(diffs["diff"], yy, c=colors, zorder=3)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(yy, diffs["etiqueta"], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=8)
    plt.tight_layout()
    return fig


def plot_segment_errors(rep: pd.DataFrame):
    """Accuracy and cost with intervals for every diagnostic segment, grouped by dimension."""
    plt = _plt()
    rep = rep.reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.24 * len(rep) + 1.6), sharey=True)
    yy = np.arange(len(rep))
    labels = [f"{d}: {s}" for d, s in zip(rep.dimension, rep.segmento, strict=True)]
    for ax, m, title in zip(axes, ("accuracy", "cost"), ("acierto", "costo por 1.000"), strict=True):
        ax.errorbar(rep[m], yy, xerr=[rep[m] - rep[f"{m}_lo"], rep[f"{m}_hi"] - rep[m]], fmt="o", color=BLUE, capsize=2, ms=3)
        ax.axvline(np.average(rep[m], weights=rep.n), color="gray", lw=0.6, ls="--")
        ax.set_xlabel(title)
    axes[0].set_yticks(yy, labels, fontsize=6)
    axes[0].invert_yaxis()
    plt.tight_layout()
    return fig


def plot_overfit_and_curve(overfit: pd.DataFrame, curve: pd.DataFrame):
    """Left: accuracy in training and validation by fold. Right: cost against the share of training rows used."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for part, color in (("entrenamiento", GOLD), ("validación", BLUE)):
        d = overfit[overfit.parte == part]
        axes[0].plot(d.fold + 1, d.accuracy, "o-", color=color, label=part)
    axes[0].set(xlabel="fold", ylabel="acierto", title="Entrenamiento frente a validación", ylim=(0.5, 1.0))
    axes[0].set_xticks(sorted(overfit.fold.unique() + 1))
    axes[0].legend(fontsize=8)
    axes[1].errorbar(curve.fraccion * 100, curve.costo_por_1000, yerr=curve.costo_std_folds, fmt="o-", color=BLUE, capsize=3)
    axes[1].set(xlabel="% del entrenamiento de cada fold", ylabel="costo por 1.000", title="Curva de aprendizaje")
    axes[1].set_xticks(curve.fraccion * 100)
    plt.tight_layout()
    return fig
