"""The main TangledFeatures function, matching the R package."""

from __future__ import annotations

import logging
import warnings

import networkx as nx
import numpy as np
import pandas as pd

from .cleaning import DataCleaning, _make_names, clean_names
from .correlation import GeneralCor
from .forest import rf_importance

logger = logging.getLogger(__name__)


def TangledFeatures(Data: pd.DataFrame, Y_var: str, Focus_variables=(), corr_cutoff: float = 0.85,
                    RF_coverage: float = 0.95, plot: bool = False, fast_calculation: bool = False,
                    cor1: str = "pearson", cor2: str = "eta", cor3: str = "cramersV",
                    cor_ordered: str = "spearman", random_state=None,
                    n_jobs: int | None = -1) -> dict:
    """Select features in a data set with highly correlated variables.

    Groups highly correlated features, keeps the most important feature of each
    group, and returns the features that cover most of the Random Forest
    importance. Categorical features are kept whole.

    Data             : pandas DataFrame
    Y_var            : name of the dependent variable
    Focus_variables  : variables to prefer over others in their group
    corr_cutoff      : absolute correlation from which two features are linked
    RF_coverage      : share of the importance that the final features cover
    plot             : also return a heatmap (needs matplotlib) and a graph
    fast_calculation : use the first variable of each group, with fewer forests
    cor1, cor2, cor3, cor_ordered : correlation metrics, see GeneralCor
    random_state     : seed, for results that can be repeated
    n_jobs           : number of processors to use, -1 for all of them

    Returns a dict with ``Final_Variables``, ``Variable_groups``,
    ``Correlation_heatmap`` and ``Graph_plot``.
    """
    raw_names = list(Data.columns) if isinstance(Data, pd.DataFrame) else []
    cleaned = DataCleaning(Data, Y_var, dummies=False)
    data, y_var = cleaned["Cleaned_Data"], cleaned["New_Dependent"]
    focus = _clean_focus_names(Focus_variables, raw_names, list(data.columns))
    rng = np.random.default_rng(random_state)

    cor_matrix = GeneralCor(data.drop(columns=y_var), cor1, cor2, cor3, cor_ordered)
    pairs = _correlated_pairs(cor_matrix, corr_cutoff)

    var_groups: list[list[str]] = []
    heatmap = graph = None
    if len(pairs) > 0:
        graph = nx.Graph()
        graph.add_weighted_edges_from(pairs.itertuples(index=False), weight="correlation")
        var_groups = [sorted(group) for group in nx.connected_components(graph)]

        # Taken before the focus variables shrink the groups
        grouped = {name for group in var_groups for name in group}
        uncorrelated = [name for name in data.columns if name not in grouped]  # Includes y_var
        var_groups = [_keep_focus(group, focus) for group in var_groups]

        combos = _sample_combinations(var_groups, fast_calculation, rng)
        importance = _average_importance(data, y_var, uncorrelated, combos, rng, n_jobs)
        data = data[[*_drop_weaker_variables(importance, var_groups), y_var]]
        if plot:
            heatmap = _plot_heatmap(pairs)

    final = _select_by_coverage(rf_importance(data, y_var, rng, n_jobs=n_jobs), RF_coverage)
    return {"Final_Variables": final, "Variable_groups": var_groups,
            "Correlation_heatmap": heatmap, "Graph_plot": graph if plot else None}


def _clean_focus_names(focus, raw_names: list, cleaned_names: list[str]) -> list[str]:
    """Map focus variables given with their original names to the cleaned names."""
    focus = [focus] if isinstance(focus, str) else list(focus)
    mapping = dict(reversed(list(zip(raw_names, clean_names(_make_names(raw_names))))))
    focus = [mapping.get(name, name) for name in focus]
    not_found = [name for name in focus if name not in cleaned_names]
    if not_found:
        warnings.warn("Focus variables not found after cleaning: " + ", ".join(map(str, not_found)),
                      stacklevel=3)
    return focus


def _correlated_pairs(cor_matrix: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    values = cor_matrix.to_numpy()
    rows, cols = np.nonzero(np.triu(np.abs(np.nan_to_num(values)) >= cutoff, k=1))
    names = cor_matrix.columns
    return pd.DataFrame({"var1": names[rows], "var2": names[cols], "value": values[rows, cols]})


def _keep_focus(group: list[str], focus: list[str]) -> list[str]:
    """Reduce a group to its first focus variable, if it has any."""
    in_group = [name for name in focus if name in group]
    return in_group[:1] or group


def _sample_combinations(var_groups, fast_calculation: bool, rng, min_draws: int = 5):
    """Combinations with one variable from each group.

    The fast version is a single combination of the first variable of each
    group. Otherwise each variable is forced into ``min_draws`` random ones.
    """
    if fast_calculation:
        return [[group[0] for group in var_groups]]
    combos = []
    for g, group in enumerate(var_groups):
        for forced in group:
            for _ in range(min_draws):
                combo = [str(rng.choice(other)) for other in var_groups]
                combo[g] = forced
                combos.append(combo)
    return combos


def _average_importance(data, y_var, uncorrelated, combos, rng, n_jobs) -> pd.Series:
    """Average importance of each variable over the forests it was part of."""
    runs = []
    for i, combo in enumerate(combos, start=1):
        logger.info("Running RF %d of %d", i, len(combos))
        runs.append(rf_importance(data[[*uncorrelated, *combo]], y_var, rng, n_jobs=n_jobs))
    runs = pd.concat(runs)
    return runs.groupby(level=0, sort=False).mean()


def _drop_weaker_variables(importance: pd.Series, var_groups) -> list[str]:
    """Names of all variables except those beaten by another one in their group."""
    weaker = set()
    for group in var_groups:
        best = importance[importance.index.isin(group)].idxmax()
        weaker.update(name for name in group if name != best)
    return [name for name in importance.index if name not in weaker]


def _select_by_coverage(importance: pd.Series, coverage: float) -> list[str]:
    """Most important variables that together reach the requested coverage."""
    importance = importance[importance >= 0].sort_values(ascending=False, kind="stable")
    if importance.sum() <= 0:
        warnings.warn("No variable has a positive importance, returning no final variables",
                      stacklevel=3)
        return []
    reached = np.flatnonzero((importance.cumsum() / importance.sum()).to_numpy() >= coverage)
    n_keep = reached[0] + 1 if len(reached) else len(importance)
    return importance.index[:n_keep].tolist()


def _plot_heatmap(pairs: pd.DataFrame):
    """Heatmap of the correlated pairs, as a matplotlib Figure."""
    try:
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.figure import Figure
    except ImportError as error:
        raise ImportError("plot=True needs matplotlib: pip install matplotlib") from error

    table = pairs.pivot(index="var2", columns="var1", values="value")
    figure = Figure(figsize=(7, 5), layout="constrained")
    axes = figure.subplots()
    colours = LinearSegmentedColormap.from_list("correlation", ["purple", "white", "red"])
    image = axes.imshow(table, cmap=colours, vmin=-1, vmax=1, origin="lower")
    axes.set_xticks(range(table.shape[1]), table.columns, rotation=45, ha="right")
    axes.set_yticks(range(table.shape[0]), table.index)
    axes.set_xlabel("var1")
    axes.set_ylabel("var2")
    figure.colorbar(image, label="Correlation")
    return figure
