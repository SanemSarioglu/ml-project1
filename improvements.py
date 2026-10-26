"""Test two candidate improvements with 5-fold CV (F1, tuned threshold).

1. Missing-value information: preprocess_data.preprocess drops every column
   that is more than 50% NaN. Variants add, on top of its output,
   - a 0/1 "was missing" indicator for every column with NaNs, and
   - the dropped columns themselves (median-filled, standardized).
2. Logistic regression (gamma = 0.5, 200 GD steps, from the convergence
   check) instead of ridge.

preprocess_data.py is not modified: the variants wrap its output.

Usage:
    python improvements.py

Writes results/improvements.csv.
"""

import os

import numpy as np

from baselines import K, LSTSQ_LAMBDA, SEED, load_data, summarize
from evaluation import cross_validate, save_results
from models import make_reg_logistic, make_ridge
from preprocess_data import preprocess

NAN_LIMIT = 0.5  # columns above this NaN fraction are dropped by preprocess
GAMMA = 0.5
MAX_ITERS = 200


def standardize(a_tr, a_te):
    """Standardize columns with the training mean and std (std 0 -> 1).

    Args:
        a_tr (np.array): shape (N_tr, D), training columns.
        a_te (np.array): shape (N_te, D), columns to transform the same way.

    Returns:
        tuple of np.array: (a_tr, a_te), standardized.
    """
    mean, std = a_tr.mean(axis=0), a_tr.std(axis=0)
    std[std == 0] = 1
    return (a_tr - mean) / std, (a_te - mean) / std


def make_preprocess(indicators=False, readd_dropped=False):
    """Build a preprocess function: preprocess_data.preprocess plus extras.

    Everything is learned on the training part only. A bias column is always
    appended (preprocess_data.preprocess does not add one yet).

    Args:
        indicators (bool, optional): add a 0/1 "was missing" column for every
            column that has NaNs in the training part. Default to False.
        readd_dropped (bool, optional): add back the columns that preprocess
            drops for having more than NAN_LIMIT NaNs, median-filled.
            Default to False.

    Returns:
        callable: prep(x_tr, x_te) -> (x_tr, x_te).
    """

    def prep(x_tr, x_te):
        blocks_tr, blocks_te = [], []
        a_tr, a_te = preprocess(x_tr, x_te)
        blocks_tr.append(a_tr)
        blocks_te.append(a_te)

        frac = np.isnan(x_tr).mean(axis=0)
        if indicators:
            cols = (frac > 0) & (frac < 1)
            ind_tr, ind_te = standardize(
                np.isnan(x_tr[:, cols]).astype(float),
                np.isnan(x_te[:, cols]).astype(float),
            )
            blocks_tr.append(ind_tr)
            blocks_te.append(ind_te)

        if readd_dropped:
            cols = (frac > NAN_LIMIT) & (frac < 1)
            d_tr, d_te = x_tr[:, cols], x_te[:, cols]
            med = np.nanmedian(d_tr, axis=0)
            d_tr = np.where(np.isnan(d_tr), med, d_tr)
            d_te = np.where(np.isnan(d_te), med, d_te)
            d_tr, d_te = standardize(d_tr, d_te)
            blocks_tr.append(d_tr)
            blocks_te.append(d_te)

        blocks_tr.insert(0, np.ones((len(x_tr), 1)))
        blocks_te.insert(0, np.ones((len(x_te), 1)))
        return np.concatenate(blocks_tr, axis=1), np.concatenate(blocks_te, axis=1)

    return prep


EXPERIMENTS = [
    ("ridge | current preprocessing", "ridge", {}),
    ("ridge | + missing indicators", "ridge", {"indicators": True}),
    (
        "ridge | + indicators + dropped columns",
        "ridge",
        {"indicators": True, "readd_dropped": True},
    ),
    ("logistic | current preprocessing", "logistic", {}),
    (
        "logistic | + indicators + dropped columns",
        "logistic",
        {"indicators": True, "readd_dropped": True},
    ),
]


def main():
    """Cross-validate every experiment and save results/improvements.csv."""
    x, y = load_data()
    models = {
        "ridge": make_ridge(LSTSQ_LAMBDA),
        "logistic": make_reg_logistic(0.0, GAMMA, MAX_ITERS),
    }

    rows = []
    for name, model, flags in EXPERIMENTS:
        res = cross_validate(x, y, models[model], make_preprocess(**flags), K, SEED)
        rows.append(summarize(name, res))
        print("  thresholds per fold:", np.round(res["thresholds"], 3), flush=True)

    os.makedirs("results", exist_ok=True)
    save_results(rows, "results/improvements.csv")
    print("\nSaved results/improvements.csv")


if __name__ == "__main__":
    main()
