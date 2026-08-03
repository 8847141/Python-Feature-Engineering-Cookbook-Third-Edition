"""Helpers to find the limits beyond which values are considered outliers."""


def find_limits(df, variable, fold, method="iqr"):
    """Return the (lower, upper) limits of a variable for a given method.

    The methods mirror the capping methods of feature-engine:

    - "iqr": first and third quartiles plus/minus `fold` times the IQR.
    - "gaussian": mean plus/minus `fold` times the standard deviation.
    - "mad": median plus/minus `fold` times the median absolute deviation.
    """
    if method == "iqr":
        q1 = df[variable].quantile(0.25)
        q3 = df[variable].quantile(0.75)
        IQR = q3 - q1
        lower_limit = q1 - (IQR * fold)
        upper_limit = q3 + (IQR * fold)
    elif method == "gaussian":
        var_mean = df[variable].mean()
        var_std = df[variable].std()
        lower_limit = var_mean - fold * var_std
        upper_limit = var_mean + fold * var_std
    elif method == "mad":
        median = df[variable].median()
        MAD = (df[variable] - median).abs().median() * 1.4826
        lower_limit = median - fold * MAD
        upper_limit = median + fold * MAD
    else:
        raise ValueError(
            f"method must be 'iqr', 'gaussian' or 'mad', got {method!r}."
        )

    return lower_limit, upper_limit


def find_outliers(df, variable, fold, method="iqr"):
    """Return a boolean Series flagging the outliers of a variable."""
    lower_limit, upper_limit = find_limits(df, variable, fold, method=method)
    return (df[variable] < lower_limit) | (df[variable] > upper_limit)
