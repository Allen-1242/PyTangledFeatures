# PyTangledFeatures

Python version of the R package [TangledFeatures](https://github.com/Allen-1242/TangledFeatures).

TangledFeatures selects features from data where many variables are highly correlated. It groups the correlated features, keeps the most important feature of each group, and returns the ones that cover most of the Random Forest importance. The features themselves are not altered, so they can be used in simple, explainable models such as linear or logistic regressions.

A version was presented at NeurIPS 2025: https://arxiv.org/pdf/2510.15005v1

## Installation

``` sh
pip install git+https://github.com/Allen-1242/PyTangledFeatures
```

To use `plot=True`, install matplotlib as well.

## Example

``` python
import numpy as np
import pandas as pd
from tangledfeatures import TangledFeatures

rng = np.random.default_rng(42)
x1, x3 = rng.normal(size=200), rng.normal(size=200)
data = pd.DataFrame({
    "x1": x1,
    "x2": x1 + rng.normal(scale=0.05, size=200),  # nearly a copy of x1
    "x3": x3,
    "target": 2 * x1 + x3 + rng.normal(scale=0.1, size=200),
})

result = TangledFeatures(data, Y_var="target", random_state=1)
result["Variable_groups"]  # [['x1', 'x2']]
result["Final_Variables"]  # x3, and one of x1 and x2
```

Use a pandas `Categorical` for categorical features, with `ordered=True` if the levels have an order. Text columns are treated as unordered categories, and missing values are replaced with 0.

Many forests are trained when there are many correlated features, so this can take several minutes. Use `fast_calculation=True` for a quicker, rougher result.

## Differences from the R package

`DataCleaning()`, `GeneralCor()` and `TangledFeatures()` have the same main arguments and defaults as in R 0.2.0.

* The Random Forest comes from scikit-learn instead of ranger, so the selected features can differ. On the housing prices data from the R package, the overlap with R was about the same as between two runs in R. With only a few features, the two versions can consistently pick a different variable from the same group, because scikit-learn and ranger grow trees differently when few features are tried at each split.
* `random_state` makes a result repeatable, and `n_jobs` sets the number of processors.
* The correlation metrics are `pearson`, `spearman`, `kendall`, `pointbiserial`, `eta` and `cramersV`. The other metrics that R gets from its `correlation` package are not available.
* The nodes in `Graph_plot` are variables. In R, they are pairs of variables.
* `Variable_groups` is an empty list, not `NULL`, when no features are correlated.

## Running the tests

``` sh
pip install -e ".[plot,test]"
pytest
```

## License

MIT
