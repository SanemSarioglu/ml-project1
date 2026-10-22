"""The 6 required methods, plus the loss and gradient helpers they share.

Conventions:
    - y has shape (N,), tx has shape (N, D), w has shape (D,).
    - Every method returns (w, loss), where w is the last weight vector and loss
      is computed at that w.
    - MSE loss is 1/(2N) * sum(e^2), with e = y - tx @ w.
    - Logistic methods expect labels in {0, 1} (use evaluation.to_01).
    - The returned loss never includes the regularization term.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def compute_mse(y, tx, w):
    """Compute the MSE loss, 1/(2N) * sum((y - tx @ w)^2).

    Args:
        y (np.array): shape (N,), targets.
        tx (np.array): shape (N, D), features.
        w (np.array): shape (D,), weights.

    Returns:
        float: the MSE loss.
    """
    e = y - tx @ w
    return float(e @ e / (2 * len(y)))


def compute_mse_gradient(y, tx, w):
    """Compute the gradient of the MSE loss with respect to w.

    Args:
        y (np.array): shape (N,), targets.
        tx (np.array): shape (N, D), features.
        w (np.array): shape (D,), weights.

    Returns:
        np.array: shape (D,), the gradient -1/N * tx.T @ e.
    """
    e = y - tx @ w
    return -tx.T @ e / len(y)


def sigmoid(t):
    """Apply the logistic function 1 / (1 + exp(-t)) element-wise.

    Written to avoid overflow in exp for large |t|.

    Args:
        t (np.array): any shape.

    Returns:
        np.array: same shape as t, values in (0, 1).
    """
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    pos = t >= 0
    out[pos] = 1 / (1 + np.exp(-t[pos]))
    exp_t = np.exp(t[~pos])
    out[~pos] = exp_t / (1 + exp_t)
    return out


def compute_logistic_loss(y, tx, w):
    """Compute the mean negative log-likelihood of logistic regression.

    Uses log(1 + exp(z)) - y * z with z = tx @ w, computed with np.logaddexp
    so that it does not overflow.

    Args:
        y (np.array): shape (N,), labels in {0, 1}.
        tx (np.array): shape (N, D), features.
        w (np.array): shape (D,), weights.

    Returns:
        float: the loss.
    """
    z = tx @ w
    return float(np.mean(np.logaddexp(0, z) - y * z))


def compute_logistic_gradient(y, tx, w):
    """Compute the gradient of the logistic loss with respect to w.

    Args:
        y (np.array): shape (N,), labels in {0, 1}.
        tx (np.array): shape (N, D), features.
        w (np.array): shape (D,), weights.

    Returns:
        np.array: shape (D,), the gradient 1/N * tx.T @ (sigmoid(tx @ w) - y).
    """
    return tx.T @ (sigmoid(tx @ w) - y) / len(y)


# ---------------------------------------------------------------------------
# Required methods
# ---------------------------------------------------------------------------


def mean_squared_error_gd(y, tx, initial_w, max_iters, gamma):
    """Linear regression with full-batch gradient descent on the MSE loss.

    Args:
        y (np.array): shape (N,), targets.
        tx (np.array): shape (N, D), features.
        initial_w (np.array): shape (D,), starting weights.
        max_iters (int): number of gradient steps.
        gamma (float): step size.

    Returns:
        tuple: (w, loss), the final weights, shape (D,), and their MSE loss (float).
    """
    w = np.asarray(initial_w, dtype=float)
    for _ in range(max_iters):
        w = w - gamma * compute_mse_gradient(y, tx, w)
    return w, compute_mse(y, tx, w)


def mean_squared_error_sgd(y, tx, initial_w, max_iters, gamma):
    """Linear regression with stochastic gradient descent on the MSE loss.

    Each step uses the gradient of one sample drawn uniformly at random
    (batch size 1). Call np.random.seed beforehand for reproducible results.

    Args:
        y (np.array): shape (N,), targets.
        tx (np.array): shape (N, D), features.
        initial_w (np.array): shape (D,), starting weights.
        max_iters (int): number of SGD steps.
        gamma (float): step size.

    Returns:
        tuple: (w, loss), the final weights, shape (D,), and their MSE loss
            on the full dataset (float).
    """
    w = np.asarray(initial_w, dtype=float)
    for _ in range(max_iters):
        i = np.random.randint(len(y))
        w = w - gamma * compute_mse_gradient(y[i : i + 1], tx[i : i + 1], w)
    return w, compute_mse(y, tx, w)


def least_squares(y, tx):
    """Linear regression with the normal equations, tx.T @ tx @ w = tx.T @ y.

    Args:
        y (np.array): shape (N,), targets.
        tx (np.array): shape (N, D), features.

    Returns:
        tuple: (w, loss), the optimal weights, shape (D,), and their MSE loss (float).
    """
    w = np.linalg.solve(tx.T @ tx, tx.T @ y)
    return w, compute_mse(y, tx, w)


def ridge_regression(y, tx, lambda_):
    """Ridge regression with the normal equations.

    Minimizes MSE(w) + lambda_ * ||w||^2, which gives
    (tx.T @ tx + 2N * lambda_ * I) @ w = tx.T @ y.

    Args:
        y (np.array): shape (N,), targets.
        tx (np.array): shape (N, D), features.
        lambda_ (float): regularization strength.

    Returns:
        tuple: (w, loss), the optimal weights, shape (D,), and their MSE loss
            without the penalty term (float).
    """
    n, d = tx.shape
    a = tx.T @ tx + 2 * n * lambda_ * np.eye(d)
    w = np.linalg.solve(a, tx.T @ y)
    return w, compute_mse(y, tx, w)


def logistic_regression(y, tx, initial_w, max_iters, gamma):
    """Logistic regression with full-batch gradient descent.

    Args:
        y (np.array): shape (N,), labels in {0, 1}.
        tx (np.array): shape (N, D), features.
        initial_w (np.array): shape (D,), starting weights.
        max_iters (int): number of gradient steps.
        gamma (float): step size.

    Returns:
        tuple: (w, loss), the final weights, shape (D,), and their logistic loss (float).
    """
    w = np.asarray(initial_w, dtype=float)
    for _ in range(max_iters):
        w = w - gamma * compute_logistic_gradient(y, tx, w)
    return w, compute_logistic_loss(y, tx, w)


def reg_logistic_regression(y, tx, lambda_, initial_w, max_iters, gamma):
    """L2-regularized logistic regression with full-batch gradient descent.

    Minimizes logistic_loss(w) + lambda_ * ||w||^2, whose gradient is
    logistic_gradient(w) + 2 * lambda_ * w.

    Args:
        y (np.array): shape (N,), labels in {0, 1}.
        tx (np.array): shape (N, D), features.
        lambda_ (float): regularization strength.
        initial_w (np.array): shape (D,), starting weights.
        max_iters (int): number of gradient steps.
        gamma (float): step size.

    Returns:
        tuple: (w, loss), the final weights, shape (D,), and their logistic loss
            without the penalty term (float).
    """
    w = np.asarray(initial_w, dtype=float)
    for _ in range(max_iters):
        grad = compute_logistic_gradient(y, tx, w) + 2 * lambda_ * w
        w = w - gamma * grad
    return w, compute_logistic_loss(y, tx, w)
