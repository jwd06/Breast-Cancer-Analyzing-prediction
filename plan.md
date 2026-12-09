# Breast Cancer Mortality Risk Prediction with XGBoost
## Project Brief
 
**Goal:** Predict whether a breast cancer patient is alive or dead (`Status`) from clinical and demographic features at diagnosis.
 
**Dataset:** SEER Breast Cancer Data (NCI SEER Program, November 2017 update), via Kaggle / IEEE DataPort.
- 4,024 female patients with infiltrating duct and lobular carcinoma, diagnosed 2006–2010
- 16 columns: demographics, tumor staging, tumor size, hormone receptor status, lymph node counts, survival months, and status
**Problem type:** Binary classification with imbalanced classes (~85% Alive, ~15% Dead).
 
**Tools:** Python, pandas, scikit-learn (Pipeline, ColumnTransformer, RandomizedSearchCV), XGBoost, matplotlib / SHAP.
 
**Success criteria:** Strong ROC-AUC and PR-AUC on a held-out test set, with good recall on the "Dead" class. Accuracy alone is not a useful metric here, because predicting "Alive" for everyone scores ~85%.
 
---
## Features
 
| Column | Type | Action |
|---|---|---|
| Age | Numeric | Keep |
| Race | Categorical | One-hot encode |
| Marital Status | Categorical | One-hot encode |
| T Stage | Ordinal (T1–T4) | Ordinal encode |
| N Stage | Ordinal (N1–N3) | Ordinal encode |
| 6th Stage | Ordinal (IIA–IIIC) | Ordinal encode (optional; derived from T + N) |
| differentiate | Categorical | **Drop**: duplicates Grade |
| Grade | Ordinal (1–4) | Map to integers |
| A Stage | Binary (Regional / Distant) | One-hot encode |
| Tumor Size | Numeric (mm) | Keep |
| Estrogen Status | Binary | One-hot encode |
| Progesterone Status | Binary | One-hot encode |
| Regional Node Examined | Numeric | Keep |
| Reginol Node Positive | Numeric | Keep |
| Survival Months | Numeric | **Drop**: target leakage |
| Status | Binary | **Target**: Dead = 1, Alive = 0 |
 
---
## Plan
 
### 1. Load and explore
- [x] Load the CSV with pandas
- [x] Check `shape`, `dtypes`, `head()`, `describe()`
- [x] Check missing values (`isna().sum()`) and duplicates
- [x] Look at the class balance of `Status`
- [x] Quick EDA: distributions of numeric features, Status rate by category
### 2. Clean (pandas)
Only steps that don't learn from the data go here.
- [x] Strip whitespace from column names (`data.columns.str.strip()`)
- [x] Strip whitespace from string values
- [x] Drop `differentiate` and `Survival Months`
- [x] Map `Status`: `{"Alive": 0, "Dead": 1}`
- [x] Map `Grade`: `"anaplastic; Grade IV"` to 4, then cast to int
- [x] Verify with `value_counts(dropna=False)`: no NaNs introduced
- [x] Separate `X` (features) and `y` (target)
### 3. Train/test split
- [x] `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)`
- [x] Lock the test set away until step 7
### 4. Preprocessing pipeline
- [x] Define column groups: numeric, ordinal, nominal
- [x] Build a `ColumnTransformer`:
  - numeric: passthrough (XGBoost needs no scaling)
  - ordinal: `OrdinalEncoder` with explicit category order (T1 < T2 < T3 < T4, etc.)
  - nominal: `OneHotEncoder(handle_unknown="ignore")`
- [x] Chain the preprocessor and `XGBClassifier` in a single `Pipeline`
### 5. Baseline model
- [x] Fit the pipeline with default XGBoost params plus `scale_pos_weight ≈ 3408/616 ≈ 5.5`
- [x] Score with 5-fold `StratifiedKFold` cross-validation on the training set (ROC-AUC, PR-AUC)
- [x] Record the baseline to compare against after tuning
### 6. Hyperparameter tuning
- [x] `RandomizedSearchCV` (or Optuna) over the pipeline, with `StratifiedKFold(5)` and `scoring="roc_auc"` or `"average_precision"`
- [x] Search space (prefix with `model__`; ranges later widened and reg_lambda/reg_alpha added, see main.py):
  - `n_estimators`: 100–1000
  - `max_depth`: 2–8
  - `learning_rate`: 0.01–0.3
  - `subsample`: 0.6–1.0
  - `colsample_bytree`: 0.6–1.0
  - `min_child_weight`: 1–10
  - `gamma`: 0–5
  - `scale_pos_weight`: 1–7
- [x] Inspect `best_params_` and `best_score_`
- [x] Final model = `search.best_estimator_` (already refit on the full training set)
### 7. Evaluate on the test set (once)
- [x] `predict_proba` on `X_test`
- [x] ROC-AUC and PR-AUC
- [x] Classification report (precision / recall / F1 for the Dead class)
- [x] Confusion matrix
- [x] ROC and precision-recall curves
- [x] Optional: tune the decision threshold to trade precision for recall
- [x] Compare against the baseline from step 5
### 8. Interpret
- [x] XGBoost feature importance (gain)
- [x] SHAP summary plot for global feature effects
- [x] Sanity-check results against clinical knowledge (e.g. node positivity, stage, and hormone status should matter)
### 9. Save and predict
- [x] Save the pipeline with `joblib.dump(best_model, "model.joblib")` (saved together with the decision threshold)
- [x] Write a `predict(new_data)` helper that applies the step 2 cleaning, then `best_model.predict_proba`
- [x] Test it on a few sample rows
---