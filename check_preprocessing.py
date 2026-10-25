"""Measure the effect of each proposed fix to preprocess_data.preprocess.

This does not modify preprocess_data.py. It re-implements the same steps with
switches for each fix, checks that with all fixes off it gives exactly the
same output as the original, and cross-validates each variant with a tuned
threshold. The model is ridge with a tiny lambda (practically least squares):
plain least squares crashes with a singular matrix as soon as constant columns
are kept, because preprocess_data.py does not remove them.

Usage:
    python check_preprocessing.py

Writes results/check_preprocessing.csv.
"""

import os

import numpy as np

from baselines import K, SEED, load_data, summarize
from evaluation import cross_validate, save_results
from models import make_ridge

LAMBDA = 1e-6  # small enough not to change the fit, large enough to avoid singularity

NAN_LIMIT = 0.5  # same constants as preprocess_data.py
N_DISTINCT_CATEGORICAL = 20


def preprocess_variant(x_tr, x_te, add_bias=False, keep_categorical=False, fix_mode=False):
    """Re-implementation of preprocess_data.preprocess with a switch per fix.

    With every switch off, it reproduces the original function exactly.

    Args:
        x_tr (np.array): shape (N_tr, D), raw training features.
        x_te (np.array): shape (N_te, D), raw features to transform the same way.
        add_bias (bool, optional): append a column of ones. Default to False.
        keep_categorical (bool, optional): return the categorical columns
            (standardized like the continuous ones) instead of dropping them.
            Default to False.
        fix_mode (bool, optional): fill categorical NaNs with the most frequent
            value, instead of the most frequent value of the NaN mask (which
            the original does). Default to False.

    Returns:
        tuple of np.array: (x_tr, x_te), the transformed features.
    """
    keep = np.isnan(x_tr).mean(axis=0) <= NAN_LIMIT
    x_tr, x_te = x_tr[:, keep].copy(), x_te[:, keep].copy()

    n_distinct = np.array([len(np.unique(c[~np.isnan(c)])) for c in x_tr.T])
    categorical = np.flatnonzero(n_distinct < N_DISTINCT_CATEGORICAL)
    continuous = np.flatnonzero(n_distinct >= N_DISTINCT_CATEGORICAL)

    med = np.nanmedian(x_tr[:, continuous], axis=0)
    for j, c in enumerate(continuous):
        x_tr[np.isnan(x_tr[:, c]), c] = med[j]
        x_te[np.isnan(x_te[:, c]), c] = med[j]

    for c in categorical:
        valid = ~np.isnan(x_tr[:, c])
        source = x_tr[valid, c] if fix_mode else valid
        labels, counts = np.unique(source, return_counts=True)
        mode = labels[np.argmax(counts)]
        x_tr[~valid, c] = mode
        x_te[np.isnan(x_te[:, c]), c] = mode

    cols = np.r_[continuous, categorical] if keep_categorical else continuous
    mean = x_tr[:, cols].mean(axis=0)
    std = x_tr[:, cols].std(axis=0)
    std[std == 0] = 1
    x_tr = (x_tr[:, cols] - mean) / std
    x_te = (x_te[:, cols] - mean) / std

    if add_bias:
        x_tr = np.c_[np.ones(len(x_tr)), x_tr]
        x_te = np.c_[np.ones(len(x_te)), x_te]
    return x_tr, x_te


def check_matches_original(x):
    """Assert that preprocess_variant with all fixes off equals the original.

    Imports preprocess_data only here, because importing it currently loads the
    whole dataset and runs its tests (about a minute).

    Args:
        x (np.array): shape (N, D), raw features; a slice is used for speed.
    """
    from preprocess_data import preprocess

    x_tr, x_te = x[:20000], x[20000:25000]
    ours = preprocess_variant(x_tr, x_te)
    theirs = preprocess(x_tr, x_te)
    assert all(np.allclose(a, b) for a, b in zip(ours, theirs))
    print("preprocess_variant with all fixes off == original preprocess\n")


VARIANTS = [
    ("original", {}),
    ("+ bias column", {"add_bias": True}),
    ("+ bias + keep categorical", {"add_bias": True, "keep_categorical": True}),
    ("+ bias + keep categorical + fixed mode",
     {"add_bias": True, "keep_categorical": True, "fix_mode": True}),
]


def main():
    """Cross-validate every variant and save results/check_preprocessing.csv."""
    x, y = load_data()
    check_matches_original(x)

    rows = []
    for name, flags in VARIANTS:

        def prep(x_tr, x_te, flags=flags):
            return preprocess_variant(x_tr, x_te, **flags)

        res = cross_validate(x, y, make_ridge(LAMBDA), prep, K, SEED)
        rows.append(summarize(name, res))
        print("  thresholds per fold:", np.round(res["thresholds"], 3))

    os.makedirs("results", exist_ok=True)
    save_results(rows, "results/check_preprocessing.csv")
    print("\nSaved results/check_preprocessing.csv")


if __name__ == "__main__":
    main()
