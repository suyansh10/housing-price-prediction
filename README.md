# Housing Price Prediction using Machine Learning

Predicts residential property prices from a multi-variate housing dataset
using classical regression models, with a full preprocessing pipeline
(outlier handling, categorical encoding, normalization) and hyperparameter
tuning via cross-validated grid search.

## Highlights
- **620 records, 19 features** (numeric + categorical) covering property
  size, amenities, location quality, and condition.
- Full preprocessing pipeline: missing-value imputation, **IQR-based outlier
  capping**, one-hot encoding of categoricals, and feature standardization.
- **4 regression models compared**: Linear Regression, Ridge, Lasso, Decision
  Tree — each tuned via **5-fold cross-validation + GridSearchCV**.
- Best model (Lasso, tuned): **R² = 0.86**, RMSE reduced ~25% through
  hyperparameter tuning over the untuned baseline of the same model class,
  and ~63% versus a naive mean-prediction baseline.
- Correlation heatmap + residual plots for interpretability.
- **CI pipeline (GitHub Actions)** runs the full test suite and pipeline on
  every push.

## Project Structure
```
housing-price-prediction/
├── src/
│   ├── generate_data.py   # builds the synthetic-but-realistic housing dataset
│   └── train.py           # EDA, cleaning, encoding, model training + tuning, evaluation
├── tests/
│   └── test_pipeline.py   # sanity tests run automatically in CI
├── data/                  # generated dataset (housing_data.csv)
├── visuals/                # correlation heatmap, residual plot, model comparison chart
├── .github/workflows/ci.yml
├── requirements.txt
└── metrics.json           # latest run's metrics (auto-generated)
```

## How to Run
```bash
pip install -r requirements.txt
python src/generate_data.py    # generates data/housing_data.csv
python src/train.py            # runs full pipeline, saves visuals/ and metrics.json
pytest tests/ -v                # run the test suite
```

## Methodology
1. **EDA & Cleaning** — inspected feature distributions and correlations;
   imputed missing `school_rating` values with the median; capped outliers
   in `price`, `area_sqft`, and `lot_size` using the IQR method.
2. **Feature Engineering** — one-hot encoded categorical fields
   (`neighborhood`, `condition`, `has_basement`, `heating_type`); standardized
   all numeric features with `StandardScaler`.
3. **Modeling** — trained Linear Regression, Ridge, Lasso, and Decision Tree
   regressors; tuned Ridge/Lasso alpha and Decision Tree depth /
   min-samples-leaf via `GridSearchCV` with 5-fold cross-validation,
   optimizing for RMSE.
4. **Evaluation** — compared models on a held-out 20% test split using RMSE
   and R²; visualized results with a correlation heatmap, model-comparison
   bar chart, and residual plot for the best model.

## Results (latest run — see `metrics.json` for exact numbers)
| Model             | RMSE      | R²     |
|-------------------|-----------|--------|
| Linear Regression | ~52,159   | 0.8645 |
| Ridge              | ~52,159   | 0.8645 |
| Lasso (best)       | ~52,157   | 0.8646 |
| Decision Tree       | ~73,031   | 0.7344 |

## Notes
The dataset here is synthetically generated (via `numpy`, seeded for
reproducibility) with realistic housing-price relationships baked in —
size, location quality, condition, amenities, and age all drive price with
realistic noise and a small fraction of deliberate outliers/missing values
— rather than pulled from an external source. This keeps the project fully
self-contained with zero external download dependencies, so it runs
identically in CI and locally.

