# Customer Churn Prediction

A machine learning project that predicts whether a bank customer is likely to churn (exit the bank) based on their demographic, account, and transaction information. This was built as part of a Kaggle competition (`mlp-kaggle-assignment-2-may-2026-term`).

## Problem Statement

Customer retention is a critical concern for financial institutions, since acquiring a new customer typically costs far more than retaining an existing one. This project builds a binary classification model that flags customers at high risk of churning, so the bank can intervene proactively.

## Dataset

- **Source:** Kaggle competition dataset (bank customer records)
- **Training set:** 90,000 instances, 12 features
- **Target:** `exit_status` — binary (0 = stayed, 1 = churned)
- **Features:** demographic info (age, gender, geography), account details (credit score, account balance, product count, tenure), and behavioral indicators (is_active, has_card, estimated salary)

> **Note on test labels:** As with any Kaggle competition, the test set's true labels are withheld by Kaggle to score leaderboard submissions fairly. Model evaluation in this notebook is instead done using a held-out validation split from the labeled training data.

## Approach

1. **Exploratory Data Analysis** — examined distributions, skewness, correlations, and class balance across numerical and categorical features.
2. **Data Cleaning** — imputed missing values (median for numerical, most-frequent for categorical), checked for duplicates and outliers, and dropped uninformative identifier columns.
3. **Visualization** — histograms, violin plots, and target-conditional heatmaps to understand which features separate churned vs. retained customers.
4. **Preprocessing** — `StandardScaler` for numerical features and `OneHotEncoder` for categorical features via a `ColumnTransformer` pipeline.
5. **Model Training** — trained and compared 8 classifiers: Logistic Regression, SGD, Perceptron, Gaussian Naive Bayes, Decision Tree, Random Forest, XGBoost, and LightGBM.
6. **Hyperparameter Tuning** — used `RandomizedSearchCV` to tune Decision Tree, Random Forest, XGBoost, and LightGBM.
7. **Model Selection** — the tuned Random Forest was selected as the best-performing model.

## Results

| Model | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|
| **Tuned Random Forest** | **0.640** | 0.618 | 0.662 | 0.843 |
| Random Forest (baseline) | 0.627 | 0.539 | 0.750 | 0.812 |
| LightGBM (baseline) | 0.627 | 0.533 | 0.761 | 0.809 |
| XGBoost (baseline) | 0.614 | 0.731 | 0.529 | 0.860 |
| Decision Tree (baseline) | 0.612 | 0.520 | 0.744 | 0.802 |
| Tuned LightGBM | 0.612 | 0.733 | 0.525 | 0.860 |
| Tuned XGBoost | 0.609 | 0.729 | 0.523 | 0.859 |
| Tuned Decision Tree | 0.607 | 0.513 | 0.743 | 0.797 |
| SGD Classifier | 0.552 | 0.455 | 0.702 | 0.760 |
| Logistic Regression | 0.551 | 0.443 | 0.728 | 0.750 |
| Gaussian Naive Bayes | 0.504 | 0.532 | 0.479 | 0.801 |
| Perceptron | 0.500 | 0.418 | 0.623 | 0.738 |

**Key insight:** Feature importance analysis showed `age`, `product_count`, and `is_active` were the strongest predictors of churn — older customers and less-engaged customers were more likely to leave.

## Tech Stack

- Python, pandas, NumPy
- scikit-learn (preprocessing, pipelines, model selection)
- XGBoost, LightGBM
- Matplotlib, Seaborn (visualization)

## Project Structure

```
customer-churn-prediction/
├── customer_churn_prediction.ipynb   # full analysis and modeling notebook
└── README.md
```

## How to Run

1. Clone this repository.
2. Install dependencies: `pip install pandas numpy scikit-learn xgboost lightgbm seaborn matplotlib scipy`
3. Open `customer_churn_prediction.ipynb` in Jupyter Notebook / JupyterLab.
4. The notebook expects the Kaggle competition's `train.csv` and `test.csv` files (available from the competition page) to be placed in the appropriate input path, or the paths can be updated to point to your local copy of the data.
