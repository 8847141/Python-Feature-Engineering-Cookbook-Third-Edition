"""Utilities shared by the recipes of the book.

The notebooks live in the chapter folders, so they add the repository root to
the path before importing from this package::

    import sys
    sys.path.append("..")

    from fe_utils import diagnostic_plots
"""

from fe_utils.datasets import (
    load_breast_cancer_data,
    load_california_housing,
    split,
)
from fe_utils.outliers import find_limits, find_outliers
from fe_utils.plots import diagnostic_plots, make_qqplot, plot_boxplot_and_hist

__all__ = [
    "diagnostic_plots",
    "find_limits",
    "find_outliers",
    "load_breast_cancer_data",
    "load_california_housing",
    "make_qqplot",
    "plot_boxplot_and_hist",
    "split",
]
