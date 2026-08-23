# Customer Churn Prediction

A binary classification project predicting whether a bank customer will churn (exit), built for a Kaggle-style classroom competition (`mlp-kaggle-assignment-2-may-2026-term`).

## Problem statement

Customer retention is cheaper than acquisition, so banks want to flag at-risk customers before they leave. This notebook builds a model that predicts customer exit (`exit_status`) from demographic, account, and activity data, and identifies which features drive churn.

## Dataset

- **Train:** 90,000 rows × 14 columns | **Test:** held-out set with the same schema (minus the label)
- **Target:** `exit_status` (0 = stayed, 1 = churned) — imbalanced toward the majority class
- **Features:**
  | Column | Type | Notes |
  |---|---|---|
  | `id`, `customer_id`, `last_name` | identifier | dropped before modeling |
  | `credit_score` | numeric | ~10% missing |
  | `country`, `gender` | categorical | `country` has missing values |
  | `age` | numeric | right-skewed, log-transformed |
  | `tenure` | numeric | years with the bank |
  | `acc_balance` | numeric | account balance, some missing |
  | `prod_count` | numeric | number of products held, some missing |
  | `has_card`, `is_active` | binary | credit card ownership, activity flag |
  | `estimated_salary` | numeric | |

## Approach

1. **EDA** — dtype breakdown, descriptive statistics, skewness/kurtosis, correlation heatmap. `age`, `acc_balance`, `prod_count`, and `is_active` showed the strongest association with churn.
2. **Missing data** — `credit_score`, `country`, `acc_balance`, and `prod_count` had missing values. A diagnostic check (logistic regression of missingness on other features, AUC ≈ 0.51) indicated the missingness in `credit_score` is essentially MCAR, so simple imputation was used: median for numeric columns, most-frequent for categorical columns (fit on train, applied to test).
3. **Outliers** — checked via IQR; flagged but not removed, since extreme values in `credit_score`/`age`/`prod_count` looked like genuine, informative observations rather than errors.
4. **Visualization** — histograms, violin plots (feature vs. target), category bar charts, and categorical-vs-target heatmaps to understand distributions and class imbalance.
5. **Preprocessing** — `id`, `last_name`, `customer_id` dropped as non-predictive identifiers. A `ColumnTransformer` pipeline applies:
   - `log1p` + `StandardScaler` to `age` (right-skewed)
   - `StandardScaler` to the remaining numeric columns
   - `OneHotEncoder` to categorical columns (`country`, `gender`)
6. **Modeling** — baseline comparison across Logistic Regression, SGDClassifier, Perceptron, Decision Tree, Random Forest, XGBoost, and LightGBM using an 80/20 train/validation split, scored on F1 (chosen over accuracy due to class imbalance).
7. **Hyperparameter tuning** — `RandomizedSearchCV` (3-fold CV, F1-scored) for Decision Tree, Random Forest, XGBoost, and LightGBM.
8. **Final model** — best-tuned Random Forest, refit on the full training set, with feature importances inspected.
9. **Submission** — predictions generated on the test set and written to `submission.csv`.

## Results

**Baseline models** (validation set):

| Model | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|
| LightGBM | 0.629 | 0.534 | 0.765 | 0.810 |
| Random Forest | 0.627 | 0.536 | 0.754 | 0.811 |
| Decision Tree | 0.617 | 0.522 | 0.754 | 0.802 |
| XGBoost | 0.613 | 0.737 | 0.525 | 0.860 |
| SGDClassifier | 0.554 | 0.454 | 0.711 | 0.759 |
| Logistic Regression | 0.548 | 0.436 | 0.735 | 0.744 |
| Perceptron | 0.454 | 0.359 | 0.616 | 0.688 |

**Best model — tuned Random Forest:**

| Metric | Score |
|---|---|
| F1 | 0.639 |
| Precision | 0.609 |
| Recall | 0.673 |
| Accuracy | 0.840 |

Full classification report (validation set, n = 18,000):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 (stayed) | 0.91 | 0.88 | 0.90 | 14,209 |
| 1 (churned) | 0.61 | 0.67 | 0.64 | 3,791 |

**Key drivers of churn** (by feature importance): `age`, `prod_count`, and `is_active` were the most influential predictors.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · seaborn / matplotlib · SciPy

## Repo structure

```
customer-churn-prediction.ipynb   # full analysis: EDA → preprocessing → modeling → submission
submission.csv                    # generated at the end of the notebook (id, exit_status)
```

## How to run

1. Place `train.csv` and `test.csv` in the expected input path (originally `/kaggle/input/competitions/mlp-kaggle-assignment-2-may-2026-term/`), or update the `pd.read_csv` paths in the "Loading dataset" section.
2. Install dependencies: `pip install pandas numpy scikit-learn xgboost lightgbm seaborn matplotlib scipy`
3. Run all cells top to bottom. The hyperparameter search cells are commented out (best parameters are hardcoded from a prior run) — uncomment them to re-run the search.
4. The final cell writes predictions to `submission.csv`.

## Notes / possible next steps

- Class imbalance was handled via `class_weight='balanced'` rather than resampling (SMOTE, undersampling) — worth comparing.
- Threshold tuning (beyond the default 0.5 cutoff) could further trade off precision/recall depending on business cost of false negatives vs. false positives.
- `customer_id` was dropped as a non-informative identifier despite its multimodal-looking distribution, since it showed negligible correlation with the target.
