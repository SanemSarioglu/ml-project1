"""Wrap the 6 methods of implementations.py in the fit(y, x) -> w interface.

evaluation.cross_validate and evaluation.grid_search take a `fit(y, x) -> w`
function with labels in {-1, 1}. Each make_* function below returns such a
`fit`, with the hyperparameters fixed. They are written as factories so that
grid_search can build one per combination:

    grid_search(x, y, make_ridge, {"lambda_": [1e-5, 1e-3]}, preprocess=...)

The logistic wrappers convert labels to {0, 1} before training. All models
return w, and their scores are x @ w (for logistic models, sigmoid is monotone,
so thresholding x @ w is equivalent to thresholding the probability).
"""

import numpy as np

from evaluation import to_01
from implementations import (
    least_squares,
    logistic_regression,
    mean_squared_error_gd,
    mean_squared_error_sgd,
    reg_logistic_regression,
    ridge_regression,
)


def make_least_squares():
    """Build a fit function for least squares (no hyperparameters).

    Returns:
        callable: fit(y, x) -> w, with y in {-1, 1}.
    """

    def fit(y, x):
        return least_squares(y, x)[0]

    return fit


def make_ridge(lambda_):
    """Build a fit function for ridge regression.

    Args:
        lambda_ (float): regularization strength.

    Returns:
        callable: fit(y, x) -> w, with y in {-1, 1}.
    """

    def fit(y, x):
        return ridge_regression(y, x, lambda_)[0]

    return fit


def make_mse_gd(gamma, max_iters=500):
    """Build a fit function for linear regression with gradient descent.

    Args:
        gamma (float): step size.
        max_iters (int, optional): number of steps. Default to 500.

    Returns:
        callable: fit(y, x) -> w, with y in {-1, 1}, starting from w = 0.
    """

    def fit(y, x):
        return mean_squared_error_gd(y, x, np.zeros(x.shape[1]), max_iters, gamma)[0]

    return fit


def make_mse_sgd(gamma, max_iters=10000, seed=42):
    """Build a fit function for linear regression with SGD.

    Args:
        gamma (float): step size.
        max_iters (int, optional): number of single-sample steps. Default to 10000.
        seed (int, optional): seed for the sample order. Default to 42.

    Returns:
        callable: fit(y, x) -> w, with y in {-1, 1}, starting from w = 0.
    """

    def fit(y, x):
        np.random.seed(seed)
        return mean_squared_error_sgd(y, x, np.zeros(x.shape[1]), max_iters, gamma)[0]

    return fit


def make_logistic(gamma, max_iters=500):
    """Build a fit function for logistic regression with gradient descent.

    Args:
        gamma (float): step size.
        max_iters (int, optional): number of steps. Default to 500.

    Returns:
        callable: fit(y, x) -> w, with y in {-1, 1} (converted to {0, 1}
            internally), starting from w = 0.
    """

    def fit(y, x):
        return logistic_regression(to_01(y), x, np.zeros(x.shape[1]), max_iters, gamma)[
            0
        ]

    return fit


def make_reg_logistic(lambda_, gamma, max_iters=500):
    """Build a fit function for L2-regularized logistic regression.

    Args:
        lambda_ (float): regularization strength.
        gamma (float): step size.
        max_iters (int, optional): number of steps. Default to 500.

    Returns:
        callable: fit(y, x) -> w, with y in {-1, 1} (converted to {0, 1}
            internally), starting from w = 0.
    """

    def fit(y, x):
        return reg_logistic_regression(
            to_01(y), x, lambda_, np.zeros(x.shape[1]), max_iters, gamma
        )[0]

    return fit
