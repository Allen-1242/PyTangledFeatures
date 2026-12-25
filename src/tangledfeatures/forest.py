"""Random Forest permutation importance, following the defaults of R's ranger."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from .cleaning import is_factor, is_ordered


def _outcome_scores(y: np.ndarray, is_class: bool) -> np.ndarray:
    """One number per row, used to order the categories of a feature."""
    if not is_class:
        return y
    one_hot = np.eye(y.max() + 1)[y]
    if one_hot.shape[1] == 2:
        return one_hot[:, 1]
    # Several classes: the main direction of the class frequencies
    centred = one_hot - one_hot.mean(axis=0)
    _, vectors = np.linalg.eigh(centred.T @ centred)
    return one_hot @ vectors[:, -1]


def _encode_features(X: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    encoded = np.empty(X.shape, dtype=np.float32)
    for j in range(X.shape[1]):
        x = X.iloc[:, j]
        if not is_factor(x):
            encoded[:, j] = pd.to_numeric(x)
            continue
        codes = x.cat.codes.to_numpy()
        if is_ordered(x):
            encoded[:, j] = codes
            continue
        # Sorts categories by outcome instead of by level order
        present = np.unique(codes)
        means = np.array([scores[codes == code].mean() for code in present])
        rank = np.empty(codes.max() + 1)
        rank[present[np.argsort(means, kind="stable")]] = np.arange(len(present))
        encoded[:, j] = rank[codes]
    return encoded


def _tree_importance(estimator, X, y, in_bag, seed, is_class) -> np.ndarray:
    """Increase in out-of-bag error when each feature of one tree is shuffled."""
    importance = np.zeros(X.shape[1])
    out = np.setdiff1d(np.arange(len(X)), in_bag)
    if len(out) == 0:
        return importance
    rng = np.random.default_rng(seed)
    tree, X_out, y_out = estimator.tree_, X[out], y[out]

    def error() -> float:
        value = tree.predict(X_out)
        value = value.reshape(len(out), -1)
        if is_class:
            return float(np.mean(value.argmax(axis=1) != y_out))
        return float(np.mean((value[:, 0] - y_out) ** 2))

    baseline = error()
    # Features that the tree never splits on cannot change its error
    for j in np.unique(tree.feature[tree.feature >= 0]):
        original = X_out[:, j].copy()
        X_out[:, j] = rng.permutation(original)
        importance[j] = error() - baseline
        X_out[:, j] = original
    return importance


def rf_importance(Data: pd.DataFrame, Y_var: str, rng: np.random.Generator,
                  n_trees: int = 500, n_jobs: int | None = -1) -> pd.Series:
    """Permutation importance of each variable from a single Random Forest."""
    X, target = Data.drop(columns=Y_var), Data[Y_var]
    is_class = is_factor(target)
    y = target.cat.remove_unused_categories().cat.codes.to_numpy().astype(int) if is_class \
        else target.to_numpy(dtype=float)
    encoded = _encode_features(X, _outcome_scores(y, is_class))

    seed = int(rng.integers(2**31 - 1))
    options = dict(n_estimators=n_trees, max_features=max(1, X.shape[1] // 3),
                   n_jobs=n_jobs, random_state=seed)
    if is_class:
        forest = RandomForestClassifier(**options)
    else:
        # ranger stops splitting nodes of 5 or fewer rows
        forest = RandomForestRegressor(min_samples_split=6, **options)
    forest.fit(encoded, y)

    runs = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_tree_importance)(tree, encoded, y, in_bag, seed + i, is_class)
        for i, (tree, in_bag) in enumerate(zip(forest.estimators_, forest.estimators_samples_)))
    return pd.Series(np.mean(runs, axis=0), index=X.columns)
