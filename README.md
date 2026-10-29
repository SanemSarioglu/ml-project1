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

Run from the repository root (the code reads `data/dataset/` with a relative path):

```
python run.py
```

This writes `submission.csv`, identical to our best AIcrowd submission (F1 = 0.436 on the
AIcrowd test set). It takes about a minute and a half; ridge regression has a closed-form
solution, so the output is identical on every run.

## Repository structure

| File | Content |
|---|---|
| `implementations.py` | The 6 required methods (GD, SGD, least squares, ridge, logistic, regularized logistic) and their loss/gradient helpers |
| `run.py` | Final pipeline: loading, preprocessing, training, threshold, prediction |
| `preprocess_data.py` | `preprocess`: cleaning, imputation, standardization, one-hot encoding |
| `improvements.py` | `make_preprocess`: `preprocess` plus missing-value indicators and a bias column (used by `run.py`); also the CV experiments for these additions and for logistic regression |
| `evaluation.py` | Metrics (accuracy, precision, recall, F1), stratified k-fold CV, F1-optimal threshold, grid search |
| `models.py` | Wraps the 6 methods in the `fit(y, x) -> w` interface used by `evaluation.py` |
| `baselines.py` | Baseline experiments (constant predictor, least squares) |
| `check_preprocessing.py` | Ablation of the fixes made to `preprocess` |
| `explore_data.py` | Exploratory data analysis (prints summaries, shows plots) |
| `helpers.py` | Course-provided loading and submission helpers |
| `ML_project1.pdf` | Our report |
| `results/` | Outputs of the experiment scripts. The `.csv` tables are not committed (`*.csv` is gitignored): run the scripts below to regenerate them |

## Final pipeline (`run.py`)

1. **Load** the data with `load_csv_data` (labels in {-1, 1}).
2. **Preprocess** with `make_preprocess(indicators=True)`. Every statistic is computed on the
   training set only and applied unchanged to the test set:
   - drop columns with more than 50% missing values, and constant columns;
   - split the remaining columns into categorical (fewer than 20 distinct values) and
     continuous (20 or more);
   - fill missing values with the median (continuous) or the most frequent value (categorical);
   - standardize the continuous columns (zero mean, unit variance);
   - one-hot encode the categorical columns, leaving out the first category of each;
   - add a standardized 0/1 "was missing" indicator for every original column that has
     missing values;
   - add a bias column of ones.
3. **Train** ridge regression with λ = 1e-6 on the whole training set. This is practically
   least squares, but it does not fail on the duplicate and linearly dependent columns
   produced by one-hot encoding (`least_squares` raises "Singular matrix" on them).
4. **Choose the threshold** on the scores `x @ w` that maximizes F1 on the training set.
   This matters because only 8.8% of the samples are positive: always predicting -1
   gives 91% accuracy but F1 = 0, and a threshold of 0 gives F1 ≈ 0.10.
5. **Predict** 1 if the score is at least the threshold, else -1, and write `submission.csv`.

## Evaluation

All experiments use 5-fold stratified cross-validation (seed 42; every fold keeps the 8.8%
positive rate) and report the mean ± std of F1 over the folds, the AIcrowd metric. Inside
each fold, the preprocessing and the threshold are learned on the training part only, so
the validation part never influences any decision.

Unless stated otherwise, the model is ridge with λ = 1e-6 (practically least squares) and
the threshold is tuned as in step 4.

| Model | CV F1 |
|---|---|
| Always predict -1 | 0.000 |
| First version of `preprocess` (continuous columns only) | 0.316 |
| Current `preprocess` (one-hot categorical columns) | 0.418 |
| + missing-value indicators and bias column (**final, `run.py`**) | **0.429** |

Two variants we tried are not used in `run.py`:

- adding back the columns that are more than 50% missing gives no gain on top of the
  missing-value indicators (0.429 with ridge in both cases);
- logistic regression with gradient descent (γ = 0.5, 200 steps), on the final features
  plus those added-back columns, reaches 0.430 ± 0.004, within one standard deviation of
  ridge (0.429 ± 0.002). We keep ridge, which is faster,
  deterministic and has no step size to tune.

Each experiment script writes its results to `results/`. The tables of the report come from:

```
python baselines.py            # Table I   -> results/baselines.csv
python check_preprocessing.py  # Table II  -> results/check_preprocessing.csv
python improvements.py         # missing indicators, dropped columns, logistic regression
                               #           -> results/improvements.csv (about 15 minutes)
```

`baselines.py` caches the parsed CSVs in `data/cache.npz` on its first run (about 1 minute),
and every experiment script reuses it.

## Notes

- `load_csv_data` returns labels in {-1, 1}; logistic regression expects {0, 1}
  (`evaluation.to_01` converts them); submissions must be in {-1, 1}.
- Check the 6 methods with the course's grading tests:
  `python -m pytest --github_link <path-to-this-repo> <path-to-ML_course>/projects/project1/grading_tests`
