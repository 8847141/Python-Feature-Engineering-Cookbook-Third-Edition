import sys
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

sys.path.append(str(Path(__file__).resolve().parents[1]))

from fe_utils import (  # noqa: E402
    diagnostic_plots,
    find_limits,
    find_outliers,
    make_qqplot,
    plot_boxplot_and_hist,
)


@pytest.fixture
def df():
    return pd.DataFrame({"var": [1, 2, 3, 4, 5, 100], "other": [1, 1, 2, 2, 3, 3]})


@pytest.mark.parametrize(
    "method, limits",
    [
        ("iqr", (-1.5, 8.5)),
        ("gaussian", (-99.70931913, 138.04265247)),
        ("mad", (-3.1717, 10.1717)),
    ],
)
def test_find_limits(df, method, limits):
    lower_limit, upper_limit = find_limits(df, "var", 3 if method != "iqr" else 1.5, method)
    assert lower_limit == pytest.approx(limits[0], rel=1e-4)
    assert upper_limit == pytest.approx(limits[1], rel=1e-4)


def test_find_limits_raises_with_unknown_method(df):
    with pytest.raises(ValueError):
        find_limits(df, "var", 3, method="unknown")


def test_find_outliers(df):
    assert find_outliers(df, "var", 1.5).tolist() == [False] * 5 + [True]


@pytest.mark.parametrize("kind", ["hist", "bar"])
def test_diagnostic_plots(df, kind):
    diagnostic_plots(df, "var", kind=kind)


def test_diagnostic_plots_raises_with_unknown_kind(df):
    with pytest.raises(ValueError):
        diagnostic_plots(df, "var", kind="unknown")


def test_make_qqplot(df):
    make_qqplot(df)
    make_qqplot(df, ["var"])


def test_plot_boxplot_and_hist(df):
    plot_boxplot_and_hist(df, "var")
    plot_boxplot_and_hist(df, "var", limits=find_limits(df, "var", 1.5))
