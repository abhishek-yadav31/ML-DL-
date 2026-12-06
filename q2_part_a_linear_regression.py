"""
Assignment 2 - Q2 (Part A): Linear Regression on the Boston Housing Dataset
--------------------------------------------------------------------------
Loads the Boston Housing dataset, performs exploratory preprocessing and
feature selection, splits into train/test sets, trains a Linear Regression
pipeline, predicts housing prices, evaluates with MAE/MSE/RMSE/R^2, and
generates diagnostic visualizations.
"""

import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "boston_housing.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics: MAE, MSE, RMSE, and R^2."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def plot_part_a_results(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    feature_names: list[str],
    coefficients: np.ndarray,
    metrics: dict[str, float],
    save_path: Path,
) -> None:
    """Generate Actual vs Predicted, Residual Plot, and Standardized Coefficients."""
    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # 1. Actual vs Predicted
    ax0 = axes[0]
    ax0.scatter(y_test, y_pred, color="#1f77b4", alpha=0.75, edgecolors="white", linewidth=0.5, s=45)
    min_val = min(float(y_test.min()), float(y_pred.min()))
    max_val = max(float(y_test.max()), float(y_pred.max()))
    ax0.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal Fit (y = x)")
    ax0.set_title(f"Actual vs Predicted MEDV\n(R² = {metrics['R2']:.4f}, RMSE = {metrics['RMSE']:.3f})", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Actual MEDV ($1000s)")
    ax0.set_ylabel("Predicted MEDV ($1000s)")
    ax0.grid(True, linestyle="--", alpha=0.4)
    ax0.legend()

    # 2. Residuals vs Predicted
    ax1 = axes[1]
    ax1.scatter(y_pred, residuals, color="#ff7f0e", alpha=0.75, edgecolors="white", linewidth=0.5, s=45)
    ax1.axhline(0.0, color="black", linestyle="--", linewidth=1.5)
    ax1.set_title("Residuals vs Predicted Values", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Predicted MEDV ($1000s)")
    ax1.set_ylabel("Residual (Actual - Predicted)")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # 3. Standardized Feature Coefficients
    ax2 = axes[2]
    order = np.argsort(np.abs(coefficients))
    sorted_features = [feature_names[i] for i in order]
    sorted_coefs = coefficients[order]
    bar_colors = ["#2ca02c" if c >= 0 else "#d62728" for c in sorted_coefs]
    ax2.barh(sorted_features, sorted_coefs, color=bar_colors, alpha=0.85)
    ax2.axvline(0.0, color="black", linewidth=1.0)
    ax2.set_title("Standardized Feature Coefficients", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Coefficient Weight (on scaled features)")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.suptitle("Q2 Part A: Linear Regression on Boston Housing Dataset", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Boston Housing dataset
    df = pd.read_csv(DATA_PATH)
    print("=" * 72)
    print("Q2 PART A: LINEAR REGRESSION (BOSTON HOUSING DATASET)")
    print("=" * 72)
    print(f"Dataset shape         : {df.shape}")
    print(f"Columns               : {list(df.columns)}")
    print(f"Total missing values  : {int(df.isna().sum().sum())}")
    print(f"Duplicate rows        : {int(df.duplicated().sum())}")

    # 2. Preprocessing: ensure numeric types and inspect target distribution
    df = df.apply(pd.to_numeric, errors="coerce").dropna().drop_duplicates().reset_index(drop=True)
    target_col = "MEDV"

    # 3. Feature correlation analysis and selection
    correlations = df.corr(numeric_only=True)[target_col].drop(target_col).sort_values(key=abs, ascending=False)
    print("\nFeature correlation with target (MEDV), sorted by |r|:")
    print(correlations.round(4).to_string())

    # Select features with meaningful linear correlation (|r| >= 0.30) and compare against all 13 features
    selected_features = correlations[correlations.abs() >= 0.30].index.tolist()
    all_features = [c for c in df.columns if c != target_col]
    print(f"\nSelected features (|r| >= 0.30, n={len(selected_features)}): {selected_features}")

    # 4. Split dataset into training and testing sets (80/20)
    X_sel = df[selected_features]
    X_all = df[all_features]
    y = df[target_col].to_numpy(dtype=float)

    X_train_sel, X_test_sel, y_train, y_test = train_test_split(
        X_sel, y, test_size=0.20, random_state=42
    )
    X_train_all, X_test_all, _, _ = train_test_split(
        X_all, y, test_size=0.20, random_state=42
    )
    print(f"Training samples      : {len(X_train_sel)}")
    print(f"Testing samples       : {len(X_test_sel)}")

    # 5. Train Linear Regression models (Selected features vs All features)
    selected_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    selected_pipeline.fit(X_train_sel, y_train)

    full_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    full_pipeline.fit(X_train_all, y_train)

    # 6. Predict housing prices
    y_train_pred_sel = selected_pipeline.predict(X_train_sel)
    y_test_pred_sel = selected_pipeline.predict(X_test_sel)
    y_test_pred_all = full_pipeline.predict(X_test_all)

    sample_df = pd.DataFrame({
        "Actual_MEDV": np.round(y_test[:10], 2),
        "Predicted_Selected": np.round(y_test_pred_sel[:10], 2),
        "Abs_Error_Selected": np.round(np.abs(y_test[:10] - y_test_pred_sel[:10]), 2),
        "Predicted_All13": np.round(y_test_pred_all[:10], 2),
    })
    print("\nSample Test Predictions (first 10 test houses, in $1000s):")
    print(sample_df.to_string(index=False))

    # 7. Evaluate using MAE, MSE, RMSE, R^2
    train_metrics_sel = evaluate_predictions(y_train, y_train_pred_sel)
    test_metrics_sel = evaluate_predictions(y_test, y_test_pred_sel)
    test_metrics_all = evaluate_predictions(y_test, y_test_pred_all)

    eval_df = pd.DataFrame([
        {"Model": f"Selected Features ({len(selected_features)}) - Train", **train_metrics_sel},
        {"Model": f"Selected Features ({len(selected_features)}) - Test", **test_metrics_sel},
        {"Model": "All Features (13) - Test", **test_metrics_all},
    ]).round(4)

    print("\nModel Evaluation Metrics:")
    print(eval_df.to_string(index=False))

    reg = selected_pipeline.named_steps["regressor"]
    print(f"\nSelected-Feature Model Intercept: {reg.intercept_:.4f}")
    coef_df = pd.DataFrame({
        "Feature": selected_features,
        "Standardized_Coef": np.round(reg.coef_, 4),
    }).sort_values(by="Standardized_Coef", key=abs, ascending=False)
    print("\nStandardized Regression Coefficients (Selected Features):")
    print(coef_df.to_string(index=False))

    plot_path = OUTPUT_DIR / "q2_part_a_linear_regression.png"
    plot_part_a_results(
        y_test=y_test,
        y_pred=y_test_pred_sel,
        feature_names=selected_features,
        coefficients=reg.coef_,
        metrics=test_metrics_sel,
        save_path=plot_path,
    )
    print(f"\nSaved visualization: {plot_path}")


if __name__ == "__main__":
    main()
