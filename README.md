# ML Project 1 – Predicting coronary heart disease (MICHD)

EPFL CS-433 Machine Learning, Fall 2026.

**Team:** Sanem Sarioglu, Ozan Erdal, Ana Zaric

## Setup

Only the Python standard library, NumPy, and matplotlib/seaborn (plots only) are allowed.
The grading environment uses Python 3.9 and NumPy 1.23.

The dataset is **not** in the repository (too large for GitHub). Get `dataset_to_release.zip`
from the course repo (`projects/project1/data/`) and unzip it into `data/` so that you have:

```
data/dataset/x_train.csv
data/dataset/y_train.csv
data/dataset/x_test.csv
```

## Reproducing our submission

```
python run.py
```

This writes `submission.csv`, identical to our best AIcrowd submission.

## Repository structure

| File | Content |
|---|---|
| `implementations.py` | The 6 required methods (GD, SGD, least squares, ridge, logistic, regularized logistic) |
| `run.py` | Full pipeline: loading, preprocessing, training, prediction |
| `helpers.py` | Course-provided loading and submission helpers |

## Notes

- `load_csv_data` returns labels in {-1, 1}; logistic regression expects {0, 1};
  submissions must be in {-1, 1}.
