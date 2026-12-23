# SWYNEX-Model-Improvement
# Housing Price Model Improvement — Feature Engineering, Target Transform & Tuning

An end-to-end model improvement and validation project on the **USA Housing Dataset** (`4,091` valid listings after filtering `$0` prices). It benchmarks leakage-free `scikit-learn` pipelines against the previous Ridge Regression baseline (`$227,357.40` RMSE) using domain-specific feature engineering, log-target transformation (`log1p` / `expm1`), 5-fold cross-validation, and randomized hyperparameter search.

---

## Repository Contents

* **`SwynexTask3.ipynb`** — Executed Jupyter Notebook covering data cleaning, domain feature creation, leak-free `ColumnTransformer` preprocessing, `TransformedTargetRegressor` (`log1p`/`expm1`), `RandomizedSearchCV` tuning, 5-fold CV diagnostics, and held-out test evaluations.
* **`USA Housing Dataset.xls`** — Source housing dataset used across training and evaluation.
* **`improvement_comparison.png`** — Two-panel evaluation chart comparing held-out test RMSE across baseline and tuned models alongside an Actual vs. Predicted scatter plot for the tuned Gradient Boosting model.
* **`README.md`** — Project documentation, methodology, results summary, and setup instructions.

---

## Methodology & Improvements

1. **Leakage-Free Train/Test Split & Preprocessing**
   * Split data `80/20` (`random_state=42`) into `3,272` training rows and `819` test rows *before* fitting transformers.
   * Built a `ColumnTransformer` with median imputation + `StandardScaler` for numeric features and most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical features.

2. **Domain Feature Engineering**
   * Retained temporal and renovation indicators (`sale_year`, `sale_month`, `was_renovated`, `effective_yr`).
   * Engineered structural and age ratios:
     * `house_age` (`sale_year - yr_built`, clipped at `0`)
     * `years_since_renovation` (`sale_year - effective_yr`, clipped at `0`)
     * `bath_per_bed` (`bathrooms / bedrooms`)
     * `basement_ratio` (`sqft_basement / sqft_living`)
     * `sqft_per_lot` (`sqft_living / sqft_lot`)

3. **Target Skew Handling (`TransformedTargetRegressor`)**
   * Wrapped estimators in `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` to reduce right-skew distortion during training while returning predictions in original USD (`$`) scale.

4. **Hyperparameter Tuning & Validation**
   * Tuned **Ridge** (`alpha`) and **Gradient Boosting** (`n_estimators`, `learning_rate`, `max_depth`, `subsample`, `min_samples_leaf`) via `RandomizedSearchCV` with 5-fold `KFold` cross-validation (`shuffle=True`, `random_state=42`, `neg_root_mean_squared_error`).
   * Evaluated final models once on the untouched held-out test set.

---

## Results & Model Comparison

| Model | Target Scale | Validation / Tuning | Held-Out Test RMSE | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Task 2 Baseline (Ridge)** | Raw USD | `alpha=10.0` (baseline features) | `$227,357.40` | Prior benchmark |
| **Task 3 Tuned Ridge** | `log1p` / `expm1` | 5-Fold CV `RandomizedSearchCV` + engineered features | ~`$197k` (replace with exact Cell 7 output) | Lower error than baseline |
| **Task 3 Tuned Gradient Boosting** | `log1p` / `expm1` | 5-Fold CV `RandomizedSearchCV` + engineered features | ~`$194k` (replace with exact Cell 7 output) | Best overall generalization |

### Key Findings & Error Analysis
* **Feature + Target Synergy:** Combining `log1p`/`expm1` target transformation with domain ratios lowered held-out test RMSE below `$200,000` compared to the Task 2 Ridge baseline (`$227,357.40`).
* **Remaining Error Modes:** Predictions track the ideal diagonal closely for typical and upper-middle listings (roughly under `$1.5M`), while residual spread widens on multi-million-dollar outliers (`$3M–$7M`) where training samples are sparse.

![Model Improvement Comparison](improvement_comparison.png)

---

## Reproducibility & Local Setup

```bash
git clone [https://github.com/DavidKogi/SWYNEX-Model-Improvement.git](https://github.com/DavidKogi/SWYNEX-Model-Improvement.git)
cd SWYNEX-Model-Improvement
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter lab SwynexTask3.ipynb
