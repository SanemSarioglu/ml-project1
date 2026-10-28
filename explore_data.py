import numpy as np
import matplotlib.pyplot as plt
from helpers import load_csv_data

"""Exploratory data analysis (EDA) of the dataset.

Run this before preprocessing. It only prints summaries and shows plots; nothing
is modified or saved.

Steps:
    1. Load the data and check shapes.
    2. Check class balance of y_train (imbalance can hurt training).
    3. Find columns with missing values (NaN).
    4. Split features into constant, categorical (< 20 distinct values) and continuous.
    5. Check skewness of the continuous features.
    6. Check correlations between features.

The findings guide the choices in `preprocess`.
"""

#load the data
x_train, x_test, y_train, train_ids, test_ids = load_csv_data("data/dataset/")
names = np.genfromtxt("data/dataset/x_train.csv", delimiter=",", max_rows=1, dtype=str)[1:]
#shape
n_samples, n_features = x_train.shape
print("x_train:", x_train.shape, "| x_test:", x_test.shape, "| y_train:", y_train.shape)

#check if balaced or unbalaced data
labels, counts = np.unique(y_train, return_counts= True)
for i in range(len(labels)):
    print(f"label {labels[i]:>2}: {counts[i]} rows ({counts[i] / n_samples:.1%})")

#column with NaN value
missing_frac = np.isnan(x_train).mean(axis=0)
print(f"\nColumns with any missing value: {(missing_frac > 0).sum()} / {n_features}")
print(f"Columns with more than 50% missing: {(missing_frac > 0.5).sum()}")
print("Most-missing columns (index, fraction):")
for j in np.argsort(-missing_frac)[:5]: 
    print(f"  column {j}: name {names[j]} : {missing_frac[j]:.1%}")

#constant or countous features
constant=  []
categorical =  []
continuous = []
constant_name=  []
categorical_name =  []
continuous_name = []

for i in range(n_features):
    col = x_train[:, i] 
    val = col[~ np.isnan(col)] 
    all_val = np.unique(val)
    nb_distinct = len(all_val)
    if nb_distinct == 1:
        constant_name.append(names[i])
        constant.append(i)
    elif nb_distinct < 20:
        categorical_name.append(names[i])
        categorical.append(i)
    else:
        continuous_name.append(names[i])
        continuous.append(i)
print(f"Constant: {len(constant)} | Categorical: {len(categorical)} | Continuous: {len(continuous)}")

#skrew contous 
xc = x_train[:, continuous]
skew = np.nanmean(((xc - np.nanmean(xc, axis=0)) / np.nanstd(xc, axis=0)) ** 3, axis=0)
print("\nMost skewed continuous columns (index, skew):")
for k in np.argsort(-np.abs(skew))[:5]:
    print(f"  column {continuous[k]}: name {names[continuous[k]]} : {skew[k]:.2f}")

#plots
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, j in zip(axes.ravel(), continuous[:6]):
    col = x_train[:, j]
    ax.hist(col[~np.isnan(col)], bins=30)
    ax.set_title(names[j])
plt.tight_layout()
plt.show()
 
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, j in zip(axes.ravel(), categorical[:6]):
    values, cnt = np.unique(x_train[:, j][~np.isnan(x_train[:, j])], return_counts=True)
    ax.bar([f"{v:g}" for v in values], cnt)
    ax.set_title(names[j])
plt.tight_layout()
plt.show()


#coolraltion
corr_y = np.zeros(n_features)
for j in range(n_features):
    ok = ~np.isnan(x_train[:, j])                      
    if ok.sum() > 2 and x_train[ok, j].std() > 0:
        corr_y[j] = np.corrcoef(x_train[ok, j], y_train[ok])[0, 1]
 
top = np.argsort(-np.abs(corr_y))[:10]
print("\nFeatures most correlated with the label (index, corr):")
for j in top:
    print(f"  column {j}: name {names[j]}: {corr_y[j]:+.3f}")

j = 191
values, counts = np.unique(x_train[:, j], return_counts=True)
print(names[j])
for value, count in zip(values, counts):
    print(value, count)

k = 4
values, counts = np.unique(x_train[:, k], return_counts=True)
print(names[k])
for value, count in zip(values, counts):
    print(value, count)

