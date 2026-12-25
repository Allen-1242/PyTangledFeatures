"""Data cleaning, matching DataCleaning() in the R package."""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from pandas.api import types as pdt

_R_RESERVED = {
    "if", "else", "repeat", "while", "function", "for", "next", "break", "in",
    "TRUE", "FALSE", "NULL", "Inf", "NaN", "NA",
}


def _make_names(names) -> list[str]:
    """R's make.names(unique = TRUE)."""
    out: list[str] = []
    for name in names:
        name = str(name)
        if not re.match(r"[^\W\d_]|\.(?!\d)", name):
            name = "X" + name
        name = re.sub(r"[^\w.]", ".", name)
        out.append(name + "." if name in _R_RESERVED else name)

    seen = set(out)
    used: set[str] = set()
    for i, name in enumerate(out):
        if name in used:
            k = 1
            while f"{name}.{k}" in seen:
                k += 1
            out[i] = f"{name}.{k}"
            seen.add(out[i])
        used.add(out[i])
    return out


def _snake_case(name: str) -> str:
    name = name.replace("'", "").replace('"', "")
    name = name.replace("%", "_percent_").replace("#", "_number_")
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    if not name or name[0].isdigit():
        name = "x" + name
    name = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
    name = re.sub(r"([A-Z])([A-Z][a-z])", r"\1_\2", name)
    return name.lower()


def clean_names(names) -> list[str]:
    """Unique snake_case names, following janitor::clean_names()."""
    out: list[str] = []
    counts: dict[str, int] = {}
    for name in map(_snake_case, names):
        counts[name] = counts.get(name, 0) + 1
        candidate = name if counts[name] == 1 else f"{name}_{counts[name]}"
        while candidate in out:
            counts[name] += 1
            candidate = f"{name}_{counts[name]}"
        out.append(candidate)
    return out


def is_factor(x: pd.Series) -> bool:
    return isinstance(x.dtype, pd.CategoricalDtype)


def is_ordered(x: pd.Series) -> bool:
    return is_factor(x) and bool(x.cat.ordered)


def as_factor(x: pd.Series) -> pd.Series:
    """Convert text to an unordered categorical with sorted string levels."""
    text = x.where(x.isna(), x.astype(str)).astype(object)
    levels = sorted(text.dropna().unique())
    return pd.Series(pd.Categorical(text, categories=levels), index=x.index, name=x.name)


def _is_text(x: pd.Series) -> bool:
    return not is_factor(x) and (pdt.is_object_dtype(x) or pdt.is_string_dtype(x))


def _clean_column(x: pd.Series, encode_ordered: bool) -> pd.Series:
    if _is_text(x):
        x = as_factor(x)

    if is_ordered(x) and encode_ordered:
        # Codes start at 0 and are -1 when missing, so this also fills with 0
        return (x.cat.codes + 1).astype(float)

    if is_factor(x):
        if not x.isna().any():
            return x
        ordered = is_ordered(x)
        levels = [str(level) for level in x.cat.categories]
        if "0" not in levels:
            levels = ["0", *levels] if ordered else [*levels, "0"]
        text = x.astype(object).map(str, na_action="ignore")
        values = text.where(x.notna(), "0")
        return pd.Series(pd.Categorical(values, categories=levels, ordered=ordered),
                         index=x.index, name=x.name)

    if pdt.is_bool_dtype(x) or pdt.is_numeric_dtype(x):
        return pd.Series(x.to_numpy(dtype=float, na_value=np.nan),
                         index=x.index, name=x.name).fillna(0.0)
    return x


def DataCleaning(Data: pd.DataFrame, Y_var: str, dummies: bool = True) -> dict:
    """Clean the column names and replace missing values with 0.

    With ``dummies=True``, ordered categoricals become numbers and unordered
    ones become dummy columns. The dependent variable is never expanded.

    Returns a dict with the cleaned data (``Cleaned_Data``) and the cleaned
    name of the dependent variable (``New_Dependent``).
    """
    if not isinstance(Data, pd.DataFrame):
        raise TypeError("Data needs to be a pandas DataFrame")
    if list(Data.columns).count(Y_var) != 1:
        raise ValueError("Y_var needs to be the name of a single column in Data")

    y_pos = list(Data.columns).index(Y_var)
    names = clean_names(_make_names(Data.columns))
    new_y_var = names[y_pos]

    columns: dict[str, pd.Series] = {}
    dummy_columns: list[tuple[str, pd.Series]] = []
    for j, name in enumerate(names):
        x = _clean_column(Data.iloc[:, j], encode_ordered=dummies or j == y_pos)
        if dummies and is_factor(x) and j != y_pos:
            for level in x.cat.categories:
                dummy_columns.append((f"{name}_{level}", (x == level).astype(float)))
        else:
            columns[name] = x

    parts = [*columns.items(), *dummy_columns]
    cleaned = pd.concat([x for _, x in parts], axis=1)
    cleaned.columns = clean_names([name for name, _ in parts])
    return {"Cleaned_Data": cleaned, "New_Dependent": new_y_var}
