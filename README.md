# Customer Churn Prediction

A supervised classification project predicting whether a bank customer will exit (churn), built as a Kaggle-style competition notebook (train/test split with a `submission.csv` output).

## Overview

Customer retention is cheaper than acquisition, so banks want to flag at-risk customers before they leave. This notebook builds a model that predicts `exit_status` (0 = stays, 1 = churns) from a customer's demographics, account details, and activity, then walks through the full pipeline: EDA → cleaning → preprocessing → model comparison → hyperparameter tuning → threshold selection → interpretation → final submission.

## Data

- Source: `/kaggle/input/datasets/asifansad/inputs/{train.csv, test.csv}`
- Train set: 90,000 rows × 14 columns
- Target: `exit_status` (binary, ~21% positive class — imbalanced)

| Column | Type | Notes |
|---|---|---|
| `id`, `customer_id` | numeric | identifiers, dropped before modelling |
| `last_name` | categorical | dropped before modelling |
| `credit_score` | numeric | ~10% missing |
| `country` | categorical | missing values present |
| `gender` | categorical | complete |
| `age` | numeric | right-skewed, log-transformed |
| `tenure` | numeric | complete |
| `acc_balance` | numeric | missing values present |
| `prod_count` | numeric | missing values present |
| `has_card` | numeric (binary) | complete |
| `is_active` | numeric (binary) | complete |
| `estimated_salary` | numeric | complete |
| `exit_status` | numeric (binary) | **target** |

`credit_score`, `country`, `acc_balance`, and `prod_count` all have missing values. A logistic-regression missingness check (AUC ≈ 0.51) shows the gaps aren't correlated with other features, i.e. the data is consistent with missing-completely-at-random, so simple median/most-frequent imputation is used rather than bucketed imputation.

## Notebook structure

1. **Loading dataset** — read train/test CSVs.
2. **Exploring the dataset** — dtypes, sentinel-value check, descriptive stats, skewness, correlation heatmap. `age`, `acc_balance`, `prod_count`, and `is_active` correlate most strongly with the target.
3. **Handling missing values and duplicates** — missingness rates and mechanism check; no duplicate rows found; `id` dropped.
4. **Visualization** — histograms and violin plots of each feature, read alongside the correlation results.
5. **Preprocessing** — a `ColumnTransformer` pipeline (impute → log-transform → scale for `age`; impute → scale for other numeric columns; impute → one-hot encode for categoricals), assembled *after* an initial stratified train/validation split.
6. **Model training and evaluation** — eight baseline classifiers compared on the held-out validation set.
7. **Hyperparameter tuning** — `RandomizedSearchCV` (scored on PR-AUC) over full preprocessing+model pipelines for XGBoost, LightGBM, and Random Forest.
8. **Choosing a decision threshold** — F2-weighted precision/recall trade-off, since a missed churner (false negative) is costlier to the bank than an unnecessary retention offer (false positive).
9. **Best model inspection** — permutation importance and SHAP values to explain what the tuned model relies on.
10. **Submission to competition** — refit the winning pipeline on all labelled data at the tuned threshold, then write `submission.csv`.

## A note on the leakage fix

This version corrects a data-leakage bug present in an earlier pass of the notebook: the imputer and `ColumnTransformer` used to be fit on the *entire* training set before any train/validation split existed, so the scaler's mean/std and the one-hot categories were partly computed from what later became the "held-out" validation rows. The fix, applied throughout Sections 5–10:

1. Split into train/validation **first** (stratified on the target).
2. Bundle preprocessing and the classifier into a single `Pipeline`, so every `.fit()` call — the baseline comparison, each cross-validation fold inside `RandomizedSearchCV`, and the final refit on all labelled data — recomputes preprocessing statistics from scratch on only the data being fit, never touching validation or test rows.

A single `RANDOM_STATE = 42` is also used consistently throughout for reproducibility.

## Models compared

Baseline comparison (default hyperparameters, validation set):

| Model | PR-AUC | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| XGBoost | 0.707 | 0.625 | 0.529 | 0.765 | 0.806 |
| LightGBM | 0.705 | 0.626 | 0.531 | 0.762 | 0.807 |
| Random Forest | 0.685 | 0.627 | 0.540 | 0.747 | 0.812 |
| Decision Tree | 0.680 | 0.614 | 0.524 | 0.743 | 0.803 |
| Logistic Regression | 0.581 | 0.543 | 0.433 | 0.730 | 0.740 |
| SGD Classifier | 0.575 | 0.543 | 0.437 | 0.716 | 0.745 |
| Naive Bayes | 0.546 | 0.491 | 0.526 | 0.460 | 0.798 |
| Perceptron | 0.473 | 0.487 | 0.372 | 0.705 | 0.685 |

All models except XGBoost use `class_weight='balanced'`; XGBoost uses an equivalent `scale_pos_weight` for consistency.

After `RandomizedSearchCV` tuning (PR-AUC-scored, 3-fold CV) on XGBoost, LightGBM, and Random Forest, **tuned XGBoost** wins on held-out validation PR-AUC (0.707), with:
```
subsample=0.6, n_estimators=200, min_child_weight=5,
max_depth=6, learning_rate=0.03, colsample_bytree=0.8
```

## Decision threshold

At the default 0.5 cutoff, the tuned model recalls 76% of churners at 53% precision. Since missing a churner is more costly than a false alarm, the notebook instead picks the threshold that maximizes the F2 score (recall weighted twice as heavily as precision): **threshold ≈ 0.364**, giving ~86% recall at ~44% precision. This tuned threshold — not 0.5 — is what's used for the final submission.

## Interpretation

Permutation importance and SHAP largely agree: **`prod_count`** (number of products held) and **`age`** are the dominant drivers of predicted churn, with **`is_active`** a distant third.

## Requirements

```
numpy, pandas, scipy, seaborn, matplotlib
scikit-learn, xgboost, lightgbm, shap
kagglehub  (only needed if re-downloading the dataset from Kaggle)
```

## Output

Running the full notebook produces `submission.csv` with two columns, `id` and `exit_status` (the predicted class at the tuned threshold), for every row in `test.csv`.
