"""
Assignment 2 - Q2 (Part B): Polynomial Regression on the Auto MPG Dataset
-------------------------------------------------------------------------
Loads and preprocesses the Auto MPG dataset, handles missing horsepower values,
selects features, transforms inputs into polynomial features across multiple
degrees, trains Polynomial Regression models (both single-feature for curve
visualization and multi-feature for overall MPG prediction), evaluates metrics,
and generates comparison plots.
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
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "auto_mpg.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R^2 score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def build_poly_pipeline(degree: int) -> Pipeline:
    """Create a Polynomial Regression pipeline with feature scaling."""
    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])


def plot_1d_polynomial_curves(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    models_1d: dict[int, Pipeline],
    metrics_1d: dict[int, dict[str, float]],
    save_path: Path,
) -> None:
    """Plot Horsepower vs MPG scatter and Polynomial Regression curves across degrees."""
    x_min = min(float(x_train.min()), float(x_test.min()))
    x_max = max(float(x_train.max()), float(x_test.max()))
    x_grid = pd.DataFrame({"horsepower": np.linspace(x_min, x_max, 300)})

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    colors = ["#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]

    for idx, degree in enumerate(sorted(models_1d.keys())):
        ax = axes_flat[idx]
        model = models_1d[degree]
        m = metrics_1d[degree]
        y_grid = model.predict(x_grid)

        ax.scatter(x_train, y_train, color="#1f77b4", alpha=0.45, s=28, label="Train Data")
        ax.scatter(x_test, y_test, color="#17becf", alpha=0.75, s=34, marker="^", label="Test Data")
        ax.plot(
            x_grid["horsepower"],
            y_grid,
            color=colors[idx % len(colors)],
            linewidth=2.4,
            label=f"Degree {degree} Fit",
        )
        ax.set_title(
            f"Degree {degree} | Test RMSE = {m['RMSE']:.3f}, Test R² = {m['R2']:.3f}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Horsepower")
        ax.set_ylabel("Fuel Efficiency (MPG)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Q2 Part B: Polynomial Regression Curves (Horsepower vs MPG)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(
    multi_results_df: pd.DataFrame,
    y_test: np.ndarray,
    y_pred_best: np.ndarray,
    best_degree: int,
    best_metrics: dict[str, float],
    save_path: Path,
) -> None:
    """Plot Train vs Test R^2 and RMSE across degrees, plus Actual vs Predicted MPG."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    degrees = multi_results_df["Degree"].to_numpy()
    x_pos = np.arange(len(degrees))
    width = 0.35

    # 1. Train vs Test R^2
    ax0 = axes[0]
    ax0.bar(x_pos - width / 2, multi_results_df["Train_R2"], width, label="Train R²", color="#1f77b4", alpha=0.85)
    ax0.bar(x_pos + width / 2, multi_results_df["Test_R2"], width, label="Test R²", color="#2ca02c", alpha=0.85)
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels([f"Deg {d}" for d in degrees])
    ax0.set_ylim(0.0, 1.05)
    ax0.set_title("Multi-Feature Polynomial: Train vs Test R²", fontsize=11, fontweight="bold")
    ax0.set_ylabel("R² Score")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax0.legend()

    # 2. Train vs Test RMSE
    ax1 = axes[1]
    ax1.bar(x_pos - width / 2, multi_results_df["Train_RMSE"], width, label="Train RMSE", color="#ff7f0e", alpha=0.85)
    ax1.bar(x_pos + width / 2, multi_results_df["Test_RMSE"], width, label="Test RMSE", color="#d62728", alpha=0.85)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"Deg {d}" for d in degrees])
    ax1.set_title("Multi-Feature Polynomial: Train vs Test RMSE", fontsize=11, fontweight="bold")
    ax1.set_ylabel("RMSE (MPG)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    # 3. Actual vs Predicted MPG (Best Multi-Feature Degree)
    ax2 = axes[2]
    ax2.scatter(y_test, y_pred_best, color="#9467bd", alpha=0.75, edgecolors="white", linewidth=0.5, s=45)
    min_val = min(float(y_test.min()), float(y_pred_best.min()))
    max_val = max(float(y_test.max()), float(y_pred_best.max()))
    ax2.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal Fit (y = x)")
    ax2.set_title(
        f"Best Model (Degree {best_degree}): Actual vs Predicted\n"
        f"(Test R² = {best_metrics['R2']:.4f}, Test RMSE = {best_metrics['RMSE']:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Actual MPG")
    ax2.set_ylabel("Predicted MPG")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.suptitle("Q2 Part B: Multi-Feature Polynomial Regression Comparison (Auto MPG)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Auto MPG dataset
    raw_df = pd.read_csv(DATA_PATH)
    print("=" * 72)
    print("Q2 PART B: POLYNOMIAL REGRESSION (AUTO MPG DATASET)")
    print("=" * 72)
    print(f"Raw shape             : {raw_df.shape}")
    print(f"Missing values/col    :\n{raw_df.isna().sum().to_string()}")

    # 2. Handle missing values & select appropriate features
    # Drop the 6 rows with missing 'horsepower' and remove non-numeric 'car_name' identifier
    clean_df = raw_df.dropna(subset=["horsepower"]).drop(columns=["car_name"]).copy()
    clean_df = clean_df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    print(f"\nCleaned shape (dropped missing horsepower & car_name): {clean_df.shape}")

    target_col = "mpg"
    corr = clean_df.corr(numeric_only=True)[target_col].drop(target_col).sort_values(key=abs, ascending=False)
    print("\nFeature correlation with target (mpg):")
    print(corr.round(4).to_string())

    # Part B1: Single-feature Polynomial Regression (horsepower -> mpg) for curve plotting
    X_1d = clean_df[["horsepower"]]
    y = clean_df[target_col].to_numpy(dtype=float)

    X1_train, X1_test, y_train, y_test = train_test_split(
        X_1d, y, test_size=0.20, random_state=42
    )

    degrees_1d = [1, 2, 3, 4]
    models_1d: dict[int, Pipeline] = {}
    metrics_1d_test: dict[int, dict[str, float]] = {}
    rows_1d = []

    for deg in degrees_1d:
        pipe = build_poly_pipeline(deg)
        pipe.fit(X1_train, y_train)
        models_1d[deg] = pipe

        train_m = evaluate_predictions(y_train, pipe.predict(X1_train))
        test_m = evaluate_predictions(y_test, pipe.predict(X1_test))
        metrics_1d_test[deg] = test_m
        rows_1d.append({
            "Degree": deg,
            "Num_Features": pipe.named_steps["poly"].n_output_features_,
            "Train_RMSE": round(train_m["RMSE"], 4),
            "Train_R2": round(train_m["R2"], 4),
            "Test_MAE": round(test_m["MAE"], 4),
            "Test_MSE": round(test_m["MSE"], 4),
            "Test_RMSE": round(test_m["RMSE"], 4),
            "Test_R2": round(test_m["R2"], 4),
        })

    print("\n" + "-" * 72)
    print("SINGLE-FEATURE POLYNOMIAL REGRESSION (horsepower -> mpg)")
    print("-" * 72)
    print(pd.DataFrame(rows_1d).to_string(index=False))

    # Part B2: Multi-feature Polynomial Regression
    feature_cols = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin"]
    X_multi = clean_df[feature_cols]
    Xm_train, Xm_test, ym_train, ym_test = train_test_split(
        X_multi, y, test_size=0.20, random_state=42
    )

    degrees_multi = [1, 2, 3]
    models_multi: dict[int, Pipeline] = {}
    rows_multi = []
    multi_test_preds: dict[int, np.ndarray] = {}
    multi_test_metrics: dict[int, dict[str, float]] = {}

    for deg in degrees_multi:
        pipe = build_poly_pipeline(deg)
        pipe.fit(Xm_train, ym_train)
        models_multi[deg] = pipe

        y_tr_pred = pipe.predict(Xm_train)
        y_te_pred = pipe.predict(Xm_test)
        multi_test_preds[deg] = y_te_pred

        train_m = evaluate_predictions(ym_train, y_tr_pred)
        test_m = evaluate_predictions(ym_test, y_te_pred)
        multi_test_metrics[deg] = test_m

        rows_multi.append({
            "Degree": deg,
            "Poly_Features": pipe.named_steps["poly"].n_output_features_,
            "Train_RMSE": round(train_m["RMSE"], 4),
            "Train_R2": round(train_m["R2"], 4),
            "Test_MAE": round(test_m["MAE"], 4),
            "Test_MSE": round(test_m["MSE"], 4),
            "Test_RMSE": round(test_m["RMSE"], 4),
            "Test_R2": round(test_m["R2"], 4),
        })

    multi_results_df = pd.DataFrame(rows_multi)
    print("\n" + "-" * 72)
    print(f"MULTI-FEATURE POLYNOMIAL REGRESSION ({len(feature_cols)} features -> mpg)")
    print("-" * 72)
    print(multi_results_df.to_string(index=False))

    best_idx = int(multi_results_df["Test_R2"].idxmax())
    best_degree = int(multi_results_df.loc[best_idx, "Degree"])
    best_preds = multi_test_preds[best_degree]

    sample_pred_df = pd.DataFrame({
        "Actual_MPG": np.round(ym_test[:10], 2),
        "Pred_1D_Deg2": np.round(models_1d[2].predict(X1_test)[:10], 2),
        "Pred_Multi_Deg1": np.round(multi_test_preds[1][:10], 2),
        f"Pred_Multi_Deg{best_degree}": np.round(best_preds[:10], 2),
    })
    print("\nSample Test Predictions (first 10 test vehicles, MPG):")
    print(sample_pred_df.to_string(index=False))

    curves_path = OUTPUT_DIR / "q2_part_b_poly_curves.png"
    comp_path = OUTPUT_DIR / "q2_part_b_comparison.png"

    plot_1d_polynomial_curves(
        x_train=X1_train["horsepower"].to_numpy(),
        y_train=y_train,
        x_test=X1_test["horsepower"].to_numpy(),
        y_test=y_test,
        models_1d=models_1d,
        metrics_1d=metrics_1d_test,
        save_path=curves_path,
    )
    plot_model_comparison(
        multi_results_df=multi_results_df,
        y_test=ym_test,
        y_pred_best=best_preds,
        best_degree=best_degree,
        best_metrics=multi_test_metrics[best_degree],
        save_path=comp_path,
    )

    print("\nSaved visualizations:")
    print(f"  - {curves_path}")
    print(f"  - {comp_path}")


if __name__ == "__main__":
    main()
