import numpy as np
import pandas as pd
import pytest

from tangledfeatures import DataCleaning, GeneralCor, TangledFeatures


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    x1, x3 = rng.normal(size=200), rng.normal(size=200)
    return pd.DataFrame({
        "x1": x1,
        "x2": x1 + rng.normal(scale=0.05, size=200),  # Nearly a copy of x1
        "x3": x3,
        "target": 2 * x1 + x3 + rng.normal(scale=0.1, size=200),
    })


def test_correlated_columns_share_a_group_and_target_is_never_selected(data):
    result = TangledFeatures(data, "target", random_state=1)
    assert result["Variable_groups"] == [["x1", "x2"]]
    assert "x3" in result["Final_Variables"]
    assert len({"x1", "x2"} & set(result["Final_Variables"])) == 1
    assert "target" not in result["Final_Variables"]


def test_same_seed_gives_the_same_result(data):
    first = TangledFeatures(data, "target", random_state=7, fast_calculation=True)
    second = TangledFeatures(data, "target", random_state=7, fast_calculation=True)
    assert first["Final_Variables"] == second["Final_Variables"]


def test_focus_variable_wins_its_group(data):
    result = TangledFeatures(data, "target", Focus_variables="x2", random_state=1)
    assert result["Variable_groups"] == [["x2"]]
    assert "x1" not in result["Final_Variables"]


def test_categorical_target_and_no_correlated_pairs(data):
    data = data.drop(columns="x2")
    data["target"] = np.where(data["target"] > 0, "yes", "no")
    result = TangledFeatures(data, "target", random_state=1)
    assert result["Variable_groups"] == []
    assert set(result["Final_Variables"]) == {"x1", "x3"}


def test_plots(data):
    pytest.importorskip("matplotlib")
    result = TangledFeatures(data, "target", plot=True, fast_calculation=True, random_state=1)
    assert result["Correlation_heatmap"] is not None
    assert set(result["Graph_plot"].nodes) == {"x1", "x2"}


def test_cleaning_names_missing_values_and_dummies():
    raw = pd.DataFrame({
        "1stFlrSF": [1, None, 3],
        "MSZoning": ["C (all)", None, "RL"],
        "Quality": pd.Categorical(["low", None, "high"], ["low", "high"], ordered=True),
        "SalePrice": [1.0, 2.0, 3.0],
    })
    result = DataCleaning(raw, "SalePrice")
    cleaned = result["Cleaned_Data"]
    assert result["New_Dependent"] == "sale_price"
    assert cleaned.columns.tolist() == [
        "x1st_flr_sf", "quality", "sale_price", "ms_zoning_c_all", "ms_zoning_rl", "ms_zoning_0"]
    assert cleaned["x1st_flr_sf"].tolist() == [1, 0, 3]
    assert cleaned["quality"].tolist() == [1, 0, 2]
    assert raw["1stFlrSF"].isna().sum() == 1  # The input is not changed


def test_correlation_picks_a_metric_for_each_pair():
    df = pd.DataFrame({
        "number": np.arange(60.0),
        "negative": -np.arange(60.0),
        "group": np.repeat(["a", "b", "c"], 20),
        "same_group": np.repeat(["x", "y", "z"], 20),
        "constant": 1.0,
    })
    cor = GeneralCor(df)
    assert cor.loc["number", "negative"] == pytest.approx(-1)
    assert cor.loc["group", "same_group"] == pytest.approx(1)
    assert 0.9 < cor.loc["number", "group"] < 1
    assert np.isnan(cor.loc["number", "constant"])


def test_bad_input_is_rejected(data):
    with pytest.raises(TypeError, match="DataFrame"):
        DataCleaning(-1, "target")
    with pytest.raises(ValueError, match="Y_var"):
        TangledFeatures(data, "nope")
    with pytest.raises(ValueError, match="Unknown correlation metric"):
        GeneralCor(data, cor1="polychoric")
