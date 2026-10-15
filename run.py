"""Reproduces our best AIcrowd submission.

Usage:
    python run.py

Expects the dataset unzipped in data/dataset/ (x_train.csv, y_train.csv, x_test.csv).
Writes the predictions to submission.csv.
"""

import numpy as np

from helpers import load_csv_data, create_csv_submission

DATA_PATH = "data/dataset"
SEED = 42


def main():
    np.random.seed(SEED)

    # 1. Load data (labels are in {-1, 1})
    x_train, x_test, y_train, train_ids, test_ids = load_csv_data(DATA_PATH)

    # 2. Preprocessing / feature engineering

    # 3. Training

    # 4. Predict on the test set (predictions must be in {-1, 1})
    y_pred = -np.ones(x_test.shape[0], dtype=int)

    create_csv_submission(test_ids, y_pred, "submission.csv")


if __name__ == "__main__":
    main()
