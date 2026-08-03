"""Loaders for the datasets used throughout the recipes."""

from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.model_selection import train_test_split


def load_california_housing(drop_coordinates=False):
    """Return the predictors and target of the California housing dataset."""
    X, y = fetch_california_housing(return_X_y=True, as_frame=True)

    if drop_coordinates:
        X = X.drop(labels=["Latitude", "Longitude"], axis=1)

    return X, y


def load_breast_cancer_data():
    """Return the predictors and target of the breast cancer dataset."""
    return load_breast_cancer(return_X_y=True, as_frame=True)


def split(X, y, test_size=0.3, random_state=0):
    """Separate the data into training and testing sets."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
