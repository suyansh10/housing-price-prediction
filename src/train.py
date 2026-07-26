"""
train.py
End-to-end pipeline: load -> EDA -> clean/outlier handling -> encode/scale ->
train + tune 4 regression models -> evaluate -> save visuals & metrics.
"""

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

RANDOM_STATE = 42


def load_data(path="data/housing_data.csv"):
    return pd.read_csv(path)


def handle_missing_and_outliers(df):
    df = df.copy()
    # Impute missing numeric values with median
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isna().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # IQR-based outlier capping on target + key numeric predictors
    for col in ["price", "area_sqft", "lot_size"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower, upper)
        print(f"  Capped {n_outliers} outliers in '{col}' via IQR method")

    return df


def encode_and_split(df):
    df = df.copy()
    categorical_cols = ["neighborhood", "condition", "has_basement", "heating_type"]
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    X = df_encoded.drop(columns=["price"])
    y = df_encoded["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns.tolist(), scaler


def train_and_tune_models(X_train, y_train):
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    param_grids = {
        "Linear Regression": (LinearRegression(), {}),
        "Ridge": (Ridge(random_state=RANDOM_STATE), {"alpha": [0.1, 1.0, 10.0, 50.0]}),
        "Lasso": (Lasso(random_state=RANDOM_STATE, max_iter=5000), {"alpha": [0.1, 1.0, 10.0, 50.0]}),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {"max_depth": [4, 6, 8, 10, None], "min_samples_leaf": [1, 2, 5, 10]},
        ),
    }

    best_models = {}
    for name, (model, grid) in param_grids.items():
        if grid:
            search = GridSearchCV(model, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
            search.fit(X_train, y_train)
            best_models[name] = search.best_estimator_
            print(f"  {name}: best params = {search.best_params_}")
        else:
            model.fit(X_train, y_train)
            best_models[name] = model
            print(f"  {name}: no hyperparameters to tune")

    return best_models


def evaluate_models(models, X_test, y_test):
    results = {}
    for name, model in models.items():
        preds = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        results[name] = {"rmse": rmse, "r2": r2, "predictions": preds}
    return results


def baseline_rmse(y_train, y_test):
    """Naive baseline: predict the training mean for every test row."""
    mean_pred = np.full_like(y_test, fill_value=y_train.mean(), dtype=float)
    return float(np.sqrt(mean_squared_error(y_test, mean_pred)))


def save_visuals(df, results, y_test, best_name):
    # Correlation heatmap (numeric features only)
    plt.figure(figsize=(11, 9))
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, square=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("visuals/correlation_heatmap.png", dpi=150)
    plt.close()

    # Residual plot for the best model
    preds = results[best_name]["predictions"]
    residuals = y_test.values - preds
    plt.figure(figsize=(8, 6))
    plt.scatter(preds, residuals, alpha=0.5, edgecolor="k", linewidth=0.3)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted Price")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title(f"Residual Plot — {best_name}")
    plt.tight_layout()
    plt.savefig("visuals/residual_plot.png", dpi=150)
    plt.close()

    # Model comparison bar chart
    plt.figure(figsize=(8, 5))
    names = list(results.keys())
    rmses = [results[n]["rmse"] for n in names]
    bars = plt.bar(names, rmses, color=sns.color_palette("viridis", len(names)))
    plt.ylabel("RMSE (lower is better)")
    plt.title("Model Comparison — RMSE")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("visuals/model_comparison_rmse.png", dpi=150)
    plt.close()


def main():
    print("Loading data...")
    df = load_data()
    print(f"  Loaded {df.shape[0]} rows, {df.shape[1]} columns")

    print("\nHandling missing values and outliers...")
    df_clean = handle_missing_and_outliers(df)

    print("\nEncoding categoricals, scaling, and splitting...")
    X_train, X_test, y_train, y_test, feature_names, scaler = encode_and_split(df_clean)
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    print("\nTraining + tuning models (5-fold CV, GridSearchCV)...")
    models = train_and_tune_models(X_train, y_train)

    print("\nEvaluating on held-out test set...")
    results = evaluate_models(models, X_test, y_test)

    base_rmse = baseline_rmse(y_train, y_test)
    best_name = min(results, key=lambda n: results[n]["rmse"])
    best_rmse = results[best_name]["rmse"]
    rmse_reduction_pct = (base_rmse - best_rmse) / base_rmse * 100

    print("\n=== Results ===")
    summary = {}
    for name, r in results.items():
        print(f"  {name:20s} RMSE = {r['rmse']:.2f}   R^2 = {r['r2']:.4f}")
        summary[name] = {"rmse": round(r["rmse"], 2), "r2": round(r["r2"], 4)}

    print(f"\n  Baseline (mean predictor) RMSE = {base_rmse:.2f}")
    print(f"  Best model: {best_name}  (RMSE = {best_rmse:.2f}, R^2 = {results[best_name]['r2']:.4f})")
    print(f"  RMSE reduction vs. baseline: {rmse_reduction_pct:.1f}%")

    print("\nSaving visuals to visuals/ ...")
    save_visuals(df_clean, results, y_test, best_name)

    metrics_out = {
        "models": summary,
        "baseline_rmse": round(base_rmse, 2),
        "best_model": best_name,
        "best_rmse": round(best_rmse, 2),
        "best_r2": round(results[best_name]["r2"], 4),
        "rmse_reduction_pct": round(rmse_reduction_pct, 1),
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print("\nSaved metrics.json")


if __name__ == "__main__":
    main()
