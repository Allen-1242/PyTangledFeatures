"""Correlation between features of any type, matching GeneralCor() in the R package."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from pandas.api import types as pdt
from scipy import stats

from .cleaning import _is_text, as_factor, is_factor, is_ordered

METHODS = ("pearson", "spearman", "kendall", "pointbiserial", "eta", "cramersV")


def _feature_type(x: pd.Series) -> str:
    if is_ordered(x):
        return "ordered"
    if is_factor(x):
        return "factor"
    if pdt.is_numeric_dtype(x):
        return "numeric"
    return "other"


def _method(pair: set[str], cor1: str, cor2: str, cor3: str, cor_ordered: str) -> str | None:
    if "other" in pair:
        return None  # No correlation is defined for other types, such as dates
    if pair == {"numeric"}:
        return cor1
    if pair == {"numeric", "factor"}:
        return cor2
    if "factor" in pair:
        return cor3
    return cor_ordered


def cramers_v(x: np.ndarray, y: np.ndarray) -> float:
    """Bias corrected Cramer's V between two categorical features (Bergsma, 2013)."""
    observed = pd.crosstab(x, y).to_numpy(dtype=float)
    n = observed.sum()
    size = np.array(observed.shape, dtype=float)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / n
    phi2 = ((observed - expected) ** 2 / expected).sum() / n

    phi2 = max(0.0, phi2 - np.prod(size - 1) / (n - 1))
    size = size - (size - 1) ** 2 / (n - 1)
    # Not defined when nearly every row has its own category, such as an ID
    if size.min() - 1 < 1e-8:
        return np.nan
    return float(min(1.0, np.sqrt(phi2 / (size.min() - 1))))


def eta(value: np.ndarray, group: np.ndarray) -> float:
    """Bias corrected correlation ratio between a number and a categorical feature."""
    _, codes = np.unique(group, return_inverse=True)
    n, k = len(value), codes.max() + 1
    if n <= k:
        return np.nan
    means = np.bincount(codes, weights=value) / np.bincount(codes)
    within = ((value - means[codes]) ** 2).sum()
    total = ((value - value.mean()) ** 2).sum()
    return float(np.sqrt(max(0.0, 1 - (within / total) * (n - 1) / (n - k))))


def _pair_cor(x: np.ndarray, y: np.ndarray, x_type: str, method: str | None) -> float:
    if method is None:
        return np.nan
    complete = ~(np.isnan(x) | np.isnan(y))
    x, y = x[complete], y[complete]
    # A constant feature has no correlation with anything
    if len(x) == 0 or np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan
    if np.array_equal(x, y) and complete.all() and method != "eta":
        return 1.0

    if method == "cramersV":
        return cramers_v(x, y)
    if method == "eta":
        return eta(y, x) if x_type == "factor" else eta(x, y)
    if method == "spearman":
        return float(stats.spearmanr(x, y).statistic)
    if method == "kendall":
        return float(stats.kendalltau(x, y).statistic)
    # Point biserial is Pearson with the two categories coded as numbers
    if method == "pointbiserial" and min(len(np.unique(x)), len(np.unique(y))) != 2:
        raise ValueError("pointbiserial needs a feature with exactly two categories")
    return float(np.corrcoef(x, y)[0, 1])


def GeneralCor(df: pd.DataFrame, cor1: str = "pearson", cor2: str = "eta",
               cor3: str = "cramersV", cor_ordered: str = "spearman") -> pd.DataFrame:
    """Correlation matrix that picks a metric for each pair from the feature types.

    cor1        : two continuous features
    cor2        : one unordered categorical and one continuous feature
    cor3        : two categorical features, at least one of them unordered
    cor_ordered : an ordered feature and another ordered or continuous feature

    Cramer's V and eta measure strength only, so they are never negative.
    """
    metrics = ["pointbiserial" if m == "PointBiserial" else m
               for m in (cor1, cor2, cor3, cor_ordered)]
    unknown = [m for m in metrics if m not in METHODS]
    if unknown:
        raise ValueError(f"Unknown correlation metric {unknown[0]!r}. Use one of {METHODS}.")
    for argument, metric, other in (("cor1", metrics[0], ("eta", "cramersV")),
                                    ("cor2", metrics[1], ("cramersV",)),
                                    ("cor3", metrics[2], ("eta",)),
                                    ("cor_ordered", metrics[3], ("eta", "cramersV"))):
        if metric in other:
            raise ValueError(f"{metric!r} cannot be used for {argument}")

    columns, types, many_levels = [], [], []
    for j in range(df.shape[1]):
        x = df.iloc[:, j]
        if _is_text(x):
            x = as_factor(x)
        kind = _feature_type(x)
        if kind == "other":
            values = np.full(len(x), np.nan)
        elif kind == "numeric":
            values = x.to_numpy(dtype=float, na_value=np.nan)
        else:
            values = np.where(x.isna(), np.nan, x.cat.codes + 1.0)
            if kind == "factor" and len(x.cat.categories) > 2:
                many_levels.append(str(df.columns[j]))
        columns.append(values)
        types.append(kind)

    if many_levels and (metrics[1], metrics[2]) != ("eta", "cramersV"):
        warnings.warn("Metrics other than eta and cramersV depend on the arbitrary level "
                      "order of unordered factors: " + ", ".join(many_levels), stacklevel=2)

    p = len(columns)
    matrix = np.eye(p)
    for i in range(p):
        for j in range(i):
            method = _method({types[j], types[i]}, *metrics)
            matrix[i, j] = matrix[j, i] = _pair_cor(columns[j], columns[i], types[j], method)
    return pd.DataFrame(matrix, index=df.columns, columns=df.columns)
