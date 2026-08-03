"""Plotting helpers shared by the recipes."""

import matplotlib.pyplot as plt
import scipy.stats as stats
import seaborn as sns


def diagnostic_plots(df, variable, kind="hist", bins=30, figsize=(15, 6)):
    """Plot the distribution of a variable next to its Q-Q plot.

    `kind` is either "hist" for continuous variables or "bar" for discrete
    ones, in which case the value counts are plotted instead of a histogram.
    """
    if kind not in ("hist", "bar"):
        raise ValueError(f"kind must be 'hist' or 'bar', got {kind!r}.")

    plt.figure(figsize=figsize)

    plt.subplot(1, 2, 1)
    if kind == "hist":
        df[variable].hist(bins=bins)
        plt.title(f"Histogram of {variable}")
    else:
        df[variable].value_counts().sort_index().plot.bar()
        plt.title(f"Bar plot of {variable}")

    plt.subplot(1, 2, 2)
    stats.probplot(df[variable], dist="norm", plot=plt)
    plt.title(f"Q-Q plot of {variable}")

    plt.show()


def make_qqplot(df, variables=None, ncols=3, figsize=(10, 6)):
    """Plot a Q-Q plot per variable in a grid."""
    if variables is None:
        variables = list(df.columns)

    nrows = -(-len(variables) // ncols)

    plt.figure(figsize=figsize, constrained_layout=True)

    for i, var in enumerate(variables):
        ax = plt.subplot(nrows, ncols, i + 1)
        stats.probplot(df[var], dist="norm", plot=plt)
        ax.set_title(var)

    plt.show()


def plot_boxplot_and_hist(data, variable, limits=None, ymax=80):
    """Plot a boxplot on top of the histogram of a variable.

    `limits` is an optional (lower_limit, upper_limit) tuple, whose values are
    displayed as vertical lines over the histogram.
    """
    f, (ax_box, ax_hist) = plt.subplots(
        2, sharex=True, gridspec_kw={"height_ratios": (0.50, 0.85)}
    )

    sns.boxplot(x=data[variable], ax=ax_box)
    sns.histplot(data=data, x=variable, ax=ax_hist)

    if limits is not None:
        lower_limit, upper_limit = limits
        plt.vlines(x=lower_limit, ymin=0, ymax=ymax, color="r")
        plt.vlines(x=upper_limit, ymin=0, ymax=ymax, color="r")

    plt.show()
