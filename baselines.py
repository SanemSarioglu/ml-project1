"""Baseline experiments, evaluated with 5-fold stratified cross-validation.

Usage:
    python baselines.py

Writes results/baselines.csv.
"""

import os

import numpy as np

from evaluation import (
    compute_metrics,
    cross_validate,
    save_results,
    stratified_kfold_indices,
)
from helpers import load_csv_data
from models import make_ridge
from preprocess_data import preprocess

DATA_PATH = "data/dataset"
CACHE_PATH = "data/cache.npz"
SEED = 42
K = 5
# The preprocessed features have duplicate and linearly dependent columns, so
# least_squares (np.linalg.solve) fails with "Singular matrix". Ridge with a
# tiny lambda gives practically the same fit without crashing.
LSTSQ_LAMBDA = 1e-6


def load_data():
    """Load the training data, caching it as .npz because genfromtxt is slow.

    The first call parses the CSVs (about 2 minutes) and writes CACHE_PATH;
    later calls read the cache.

    Returns:
        tuple of np.array: (x_train, y_train), shapes (N, D) and (N,),
            with labels in {-1, 1}.
    """
    if os.path.exists(CACHE_PATH):
        d = np.load(CACHE_PATH)
        return d["x_train"], d["y_train"]
    x_train, x_test, y_train, train_ids, test_ids = load_csv_data(DATA_PATH)
    np.savez(
        CACHE_PATH,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        train_ids=train_ids,
        test_ids=test_ids,
    )
    return x_train, y_train


def summarize(name, res):
    """Format a cross-validation result as one row of the results table, and print it.

    Args:
        name (str): model description, used as the "model" column.
        res (dict): output of cross_validate (needs the "<metric>_mean/_std" keys).

    Returns:
        dict: keys "model", "f1", "accuracy", "precision", "recall", each metric
            formatted as "mean +- std".
    """
    row = {"model": name}
    for m in ["f1", "accuracy", "precision", "recall"]:
        row[m] = "{:.4f} +- {:.4f}".format(res[m + "_mean"], res[m + "_std"])
    print("{:<35} F1 = {}   acc = {}".format(name, row["f1"], row["accuracy"]))
    return row


def constant_baseline(y):
    """Evaluate the "always predict -1" baseline on the same CV folds.

    No training is involved; this shows that accuracy is high while F1 is 0.

    Args:
        y (np.array): shape (N,), labels in {-1, 1}.

    Returns:
        dict: "<metric>_mean" and "<metric>_std" for accuracy, precision,
            recall and f1, in the same format as cross_validate.
    """
    folds = [
        compute_metrics(y[va], -np.ones(len(va)))
        for va in stratified_kfold_indices(y, K, SEED)
    ]
    res = {}
    for m in folds[0]:
        vals = np.array([f[m] for f in folds])
        res[m + "_mean"], res[m + "_std"] = vals.mean(), vals.std()
    return res


def main():
    """Run all baselines with 5-fold CV, print them, and save results/baselines.csv."""
    lstsq_fit = make_ridge(LSTSQ_LAMBDA)
    x, y = load_data()
    print("Data: {} samples, {} features, {:.2%} positive\n".format(
        x.shape[0], x.shape[1], np.mean(y == 1)))

    rows = [summarize("always -1", constant_baseline(y))]

    res = cross_validate(x, y, lstsq_fit, preprocess, K, SEED,
                         tune_threshold=False, threshold=0.0)
    rows.append(summarize("least squares, threshold 0", res))

    res = cross_validate(x, y, lstsq_fit, preprocess, K, SEED,
                         tune_threshold=True)
    rows.append(summarize("least squares, tuned threshold", res))
    print("  thresholds per fold:", np.round(res["thresholds"], 3))

    os.makedirs("results", exist_ok=True)
    save_results(rows, "results/baselines.csv")
    print("\nSaved results/baselines.csv")


if __name__ == "__main__":
    main()
