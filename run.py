"""Reproduces our best AIcrowd submission.

Usage:
    python run.py

Expects the dataset unzipped in data/dataset/ (x_train.csv, y_train.csv, x_test.csv).
Writes the predictions to submission.csv.
"""

import numpy as np

from evaluation import best_threshold, predict_labels
from helpers import load_csv_data, create_csv_submission
from implementations import ridge_regression
from improvements import make_preprocess

DATA_PATH = "data/dataset"
SEED = 42
# Ridge with a tiny lambda: practically least squares, but does not fail on the
# duplicate columns of the preprocessed features.
LAMBDA = 1e-6
# preprocess_data.preprocess + a 0/1 "was missing" column per feature with NaNs
# + bias column (5-fold CV F1 = 0.429, against 0.418 without the indicators).
preprocess = make_preprocess(indicators=True)


def main():
    """Load the data, preprocess, train ridge, tune the threshold, write submission.csv."""
    np.random.seed(SEED)

    # 1. Load data (labels are in {-1, 1})
    x_train, x_test, y_train, train_ids, test_ids = load_csv_data(DATA_PATH)

    # 2. Preprocessing / feature engineering (learned on x_train only)
    x_train, x_test = preprocess(x_train, x_test)

    # 3. Training, then pick the F1-optimal cutoff on the training scores
    w, _ = ridge_regression(y_train, x_train, LAMBDA)
    threshold, train_f1 = best_threshold(x_train @ w, y_train)
    print("Threshold = {:.3f}, training F1 = {:.4f}".format(threshold, train_f1))

    # 4. Predict on the test set (predictions must be in {-1, 1})
    y_pred = predict_labels(x_test @ w, threshold)
    print("Predicted positive: {:.2%} of the test set".format(np.mean(y_pred == 1)))

    create_csv_submission(test_ids, y_pred, "submission.csv")


if __name__ == "__main__":
    main()
