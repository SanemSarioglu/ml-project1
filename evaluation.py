"""Evaluation toolkit: metrics, stratified splits, cross-validation, threshold tuning.

Conventions:
    - Labels are in {-1, 1} everywhere in this module (as returned by load_csv_data).
    - A model is a `fit(y, x) -> w` function; its scores are `x @ w`.
      Models that train on {0, 1} labels (logistic) convert internally.
    - Prediction rule: positive (1) if score >= threshold, else -1.
"""

import itertools

import numpy as np


# ---------------------------------------------------------------------------
# Label conversion
# ---------------------------------------------------------------------------


def to_01(y):
    """Map labels from {-1, 1} to {0, 1}.

    Use this before training logistic regression, which expects {0, 1} labels.

    Args:
        y (np.array): shape (N,), labels in {-1, 1}.

    Returns:
        np.array: shape (N,), float labels in {0, 1} (-1 -> 0, 1 -> 1).
    """
    return (np.asarray(y) + 1) / 2


def to_pm1(y):
    """Map labels from {0, 1} to {-1, 1}.

    Use this to turn logistic-regression outputs back into the submission format.

    Args:
        y (np.array): shape (N,), labels in {0, 1}.

    Returns:
        np.array: shape (N,), integer labels in {-1, 1} (0 -> -1, 1 -> 1).
    """
    return (2 * np.asarray(y) - 1).astype(int)


def predict_labels(scores, threshold=0.0):
    """Turn real-valued model scores into {-1, 1} predictions.

    Args:
        scores (np.array): shape (N,), model outputs, e.g. x @ w.
        threshold (float, optional): cutoff; scores >= threshold are predicted
            positive. Default to 0.

    Returns:
        np.array: shape (N,), integer predictions in {-1, 1}.
    """
    return np.where(scores >= threshold, 1, -1)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def confusion_counts(y_true, y_pred):
    """Count the four cells of the confusion matrix, with 1 as the positive class.

    Args:
        y_true (np.array): shape (N,), true labels in {-1, 1}.
        y_pred (np.array): shape (N,), predicted labels in {-1, 1}.

    Returns:
        tuple of int: (tp, fp, fn, tn), the true positives, false positives,
            false negatives and true negatives.
    """
    t = np.asarray(y_true) == 1
    p = np.asarray(y_pred) == 1
    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    tn = int(np.sum(~t & ~p))
    return tp, fp, fn, tn


def accuracy(y_true, y_pred):
    """Compute the fraction of correct predictions.

    Misleading on this dataset: always predicting -1 already scores about 0.91.

    Args:
        y_true (np.array): shape (N,), true labels in {-1, 1}.
        y_pred (np.array): shape (N,), predicted labels in {-1, 1}.

    Returns:
        float: accuracy in [0, 1].
    """
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def precision(y_true, y_pred):
    """Compute precision, TP / (TP + FP): how many predicted positives are real.

    Args:
        y_true (np.array): shape (N,), true labels in {-1, 1}.
        y_pred (np.array): shape (N,), predicted labels in {-1, 1}.

    Returns:
        float: precision in [0, 1]; 0 if nothing is predicted positive.
    """
    tp, fp, _, _ = confusion_counts(y_true, y_pred)
    return tp / (tp + fp) if tp + fp > 0 else 0.0


def recall(y_true, y_pred):
    """Compute recall, TP / (TP + FN): how many real positives are found.

    Args:
        y_true (np.array): shape (N,), true labels in {-1, 1}.
        y_pred (np.array): shape (N,), predicted labels in {-1, 1}.

    Returns:
        float: recall in [0, 1]; 0 if there are no positives in y_true.
    """
    tp, _, fn, _ = confusion_counts(y_true, y_pred)
    return tp / (tp + fn) if tp + fn > 0 else 0.0


def f1_score(y_true, y_pred):
    """Compute F1, the harmonic mean of precision and recall.

    Uses the equivalent form 2TP / (2TP + FP + FN), which avoids dividing by
    zero when precision or recall is undefined. This is the AIcrowd metric.

    Args:
        y_true (np.array): shape (N,), true labels in {-1, 1}.
        y_pred (np.array): shape (N,), predicted labels in {-1, 1}.

    Returns:
        float: F1 in [0, 1]; 0 if there are no positives at all.
    """
    tp, fp, fn, _ = confusion_counts(y_true, y_pred)
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom > 0 else 0.0


def compute_metrics(y_true, y_pred):
    """Compute all four classification metrics at once.

    Args:
        y_true (np.array): shape (N,), true labels in {-1, 1}.
        y_pred (np.array): shape (N,), predicted labels in {-1, 1}.

    Returns:
        dict: keys "accuracy", "precision", "recall", "f1", each a float.
    """
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


# ---------------------------------------------------------------------------
# Threshold tuning
# ---------------------------------------------------------------------------


def best_threshold(scores, y_true):
    """Find the cutoff on the scores that maximizes F1.

    Exact search over every distinct score value in O(N log N): sort the scores
    in decreasing order, and for each prefix (= "predict positive for the top i")
    get TP from a cumulative sum. Gives the same result as trying every cutoff.

    Call it on training scores, never on the data you report the score on,
    otherwise the reported F1 is optimistic.

    Args:
        scores (np.array): shape (N,), real-valued model outputs, e.g. x @ w.
        y_true (np.array): shape (N,), true labels in {-1, 1}.

    Returns:
        tuple: (threshold, f1), where threshold (float) is the cutoff such that
            predicting scores >= threshold as positive gives the best F1 (float).
            Returns (inf, 0.0) if y_true has no positives.
    """
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    is_pos = np.asarray(y_true)[order] == 1
    n_pos = is_pos.sum()
    if n_pos == 0:
        return np.inf, 0.0

    tp = np.cumsum(is_pos)
    n_pred_pos = np.arange(1, len(s) + 1)
    f1 = 2 * tp / (n_pred_pos + n_pos)

    # Only cut at the end of a group of tied scores.
    valid = np.r_[s[1:] != s[:-1], True]
    f1 = np.where(valid, f1, -1.0)
    i = int(np.argmax(f1))
    return float(s[i]), float(f1[i])


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def stratified_kfold_indices(y, k, seed=42):
    """Split the sample indices into k folds that keep the class ratio of y.

    Each class is shuffled and dealt out evenly across the folds, so every fold
    has (almost) the same share of positives as the full dataset.

    Args:
        y (np.array): shape (N,), labels.
        k (int): number of folds.
        seed (int, optional): random seed, for reproducible folds. Default to 42.

    Returns:
        list of np.array: k sorted index arrays, the validation indices of each
            fold. Together they cover every index exactly once.
    """
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        for f, chunk in enumerate(np.array_split(idx, k)):
            folds[f].append(chunk)
    return [np.sort(np.concatenate(f)) for f in folds]


def stratified_split(y, val_ratio=0.2, seed=42):
    """Split the sample indices into a training and a validation set.

    The split is stratified: both sets keep the class ratio of y.

    Args:
        y (np.array): shape (N,), labels.
        val_ratio (float, optional): fraction of each class put in the
            validation set. Default to 0.2.
        seed (int, optional): random seed, for a reproducible split. Default to 42.

    Returns:
        tuple of np.array: (train_idx, val_idx), sorted index arrays.
    """
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        n_val = int(round(val_ratio * len(idx)))
        va.append(idx[:n_val])
        tr.append(idx[n_val:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(va))


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------


def cross_validate(
    x, y, fit, preprocess=None, k=5, seed=42, tune_threshold=True, threshold=0.0
):
    """Evaluate a linear model with stratified k-fold cross-validation.

    For each fold: preprocess (learned on the training part only), train,
    choose the threshold (on training-part scores only), then score the
    validation part. The validation part never influences any decision.

    Args:
        x (np.array): shape (N, D), raw features.
        y (np.array): shape (N,), labels in {-1, 1}.
        fit (callable): fit(y_tr, x_tr) -> w, trains on labels in {-1, 1} and
            returns the weight vector w of shape (D',).
        preprocess (callable, optional): preprocess(x_tr, x_va) -> (x_tr, x_va),
            learned on x_tr and applied to both. Default to None (no preprocessing).
        k (int, optional): number of folds. Default to 5.
        seed (int, optional): random seed for the fold assignment. Default to 42.
        tune_threshold (bool, optional): if True, pick the F1-optimal cutoff on
            each fold's training scores; if False, use `threshold`. Default to True.
        threshold (float, optional): fixed cutoff, used only when
            tune_threshold is False. Default to 0.

    Returns:
        dict: with keys
            "<metric>_mean", "<metric>_std" (float) for accuracy, precision,
                recall and f1, across folds;
            "folds" (list of dict): the metrics of each fold;
            "thresholds" (list of float): the cutoff used in each fold.
    """
    folds = stratified_kfold_indices(y, k, seed)
    all_idx = np.arange(len(y))
    fold_metrics, thresholds = [], []

    for va_idx in folds:
        tr_idx = np.setdiff1d(all_idx, va_idx, assume_unique=True)
        x_tr, x_va = x[tr_idx], x[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        if preprocess is not None:
            x_tr, x_va = preprocess(x_tr, x_va)

        w = fit(y_tr, x_tr)
        thr = best_threshold(x_tr @ w, y_tr)[0] if tune_threshold else threshold

        fold_metrics.append(compute_metrics(y_va, predict_labels(x_va @ w, thr)))
        thresholds.append(thr)

    result = {"folds": fold_metrics, "thresholds": thresholds}
    for name in fold_metrics[0]:
        values = np.array([m[name] for m in fold_metrics])
        result[name + "_mean"] = float(values.mean())
        result[name + "_std"] = float(values.std())
    return result


def grid_search(x, y, make_fit, param_grid, **cv_kwargs):
    """Cross-validate every combination of hyperparameters and rank them by F1.

    Prints the CV F1 of each combination as it goes.

    Args:
        x (np.array): shape (N, D), raw features.
        y (np.array): shape (N,), labels in {-1, 1}.
        make_fit (callable): make_fit(**params) -> fit, where fit is
            (y, x) -> w. Example:
            lambda lambda_: (lambda y, x: ridge_regression(y, x, lambda_)[0])
        param_grid (dict): parameter name -> list of values to try, e.g.
            {"lambda_": [1e-4, 1e-2]}. All combinations are tried.
        **cv_kwargs: forwarded to cross_validate (preprocess, k, seed, ...).

    Returns:
        list of tuple: (params, cv_result) pairs, where params is a dict and
            cv_result is the output of cross_validate, sorted by mean F1, best first.
    """
    names = list(param_grid)
    results = []
    for values in itertools.product(*(param_grid[n] for n in names)):
        params = dict(zip(names, values))
        res = cross_validate(x, y, make_fit(**params), **cv_kwargs)
        print(
            "  {}: F1 = {:.4f} +- {:.4f}".format(params, res["f1_mean"], res["f1_std"])
        )
        results.append((params, res))
    results.sort(key=lambda r: r[1]["f1_mean"], reverse=True)
    return results


def save_results(rows, path):
    """Write a table of experiment results to a CSV file.

    Args:
        rows (list of dict): one dict per experiment; all dicts must have the
            same keys, which become the column names (taken from the first row).
        path (str): output file path, e.g. "results/baselines.csv".
    """
    import csv

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
