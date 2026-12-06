"""
Assignment 2 - Q1: Implementation of Locally Weighted Regression (LWR)
--------------------------------------------------------------------
Implements the non-parametric Locally Weighted Regression (LOWESS / LWR)
algorithm from scratch using NumPy, experiments with multiple bandwidth
parameters (tau), generates visualizations, and compares model behavior.
"""

import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "q1_lwr_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def create_sample_dataset_if_missing(csv_path: Path, seed: int = 42) -> None:
    """Create a realistic non-linear numerical dataset CSV if it does not exist."""
    if csv_path.exists():
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 120 input points in [0, 10] (unsorted intentionally to demonstrate preprocessing)
    x = rng.uniform(0.0, 10.0, size=120)
    noise = rng.normal(0.0, 0.30, size=120)
    # Non-linear relationship: sinusoidal oscillation + gradual upward trend
    y = 2.0 * np.sin(1.1 * x) + 0.35 * x + 1.5 + noise

    df = pd.DataFrame({"x": np.round(x, 4), "y": np.round(y, 4)})

    # Introduce 2 missing values and 1 duplicate row to demonstrate cleaning
    df.loc[15, "y"] = np.nan
    df.loc[72, "x"] = np.nan
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    df.to_csv(csv_path, index=False)


def load_and_preprocess_dataset(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Load the numerical dataset from CSV and perform preprocessing:
    - Inspect missing values and duplicate rows
    - Drop rows with missing values and remove duplicates
    - Sort records by the independent variable 'x'
    - Extract feature array X (with bias column) and target vector y
    """
    raw_df = pd.read_csv(csv_path)
    print("=" * 70)
    print("TASK 1 & 2: DATASET LOADING AND PREPROCESSING")
    print("=" * 70)
    print(f"Dataset path         : {csv_path}")
    print(f"Raw shape            : {raw_df.shape}")
    print(f"Missing values/col   :\n{raw_df.isna().sum().to_string()}")
    print(f"Duplicate rows       : {raw_df.duplicated().sum()}")

    # Clean missing values, duplicates, and sort by x for curve plotting
    clean_df = (
        raw_df.dropna(subset=["x", "y"])
        .drop_duplicates()
        .sort_values(by="x")
        .reset_index(drop=True)
    )

    print(f"Cleaned shape        : {clean_df.shape}")
    print("\nSummary statistics after preprocessing:")
    print(clean_df.describe().round(4).to_string())

    x_vals = clean_df["x"].to_numpy(dtype=float)
    y_vals = clean_df["y"].to_numpy(dtype=float)
    return clean_df, x_vals, y_vals


def build_design_matrix(x: np.ndarray) -> np.ndarray:
    """Prepend a column of ones (intercept/bias term) to a 1D feature array."""
    return np.column_stack((np.ones_like(x), x))


def compute_gaussian_weights(x_train: np.ndarray, x_query: float, tau: float) -> np.ndarray:
    """
    Compute Gaussian kernel weights for each training sample relative to x_query:
        w_i = exp(-(x_i - x_query)^2 / (2 * tau^2))
    """
    if tau <= 0:
        raise ValueError(f"Bandwidth parameter tau must be positive, got {tau}.")
    diff = x_train - x_query
    return np.exp(-(diff ** 2) / (2.0 * (tau ** 2)))


def lwr_predict_point(
    X_train: np.ndarray,
    x_raw: np.ndarray,
    y_train: np.ndarray,
    x_query: float,
    tau: float,
    reg: float = 1e-8,
) -> float:
    """
    Predict target value for a single query point x_query using
    Locally Weighted Regression (closed-form weighted normal equations).
    A small ridge term (reg * I) prevents singularity for very small tau.
    """
    weights = compute_gaussian_weights(x_raw, x_query, tau)
    # Apply weights efficiently without materializing an N x N matrix: X^T W X
    X_weighted = X_train * weights[:, np.newaxis]
    xtx = X_weighted.T @ X_train + reg * np.eye(X_train.shape[1])
    xty = X_weighted.T @ y_train
    theta = np.linalg.solve(xtx, xty)

    query_vec = np.array([1.0, x_query])
    return float(query_vec @ theta)


def lwr_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_queries: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Predict target values for an array of query points using LWR."""
    X_train = build_design_matrix(x_train)
    return np.array(
        [lwr_predict_point(X_train, x_train, y_train, float(xq), tau) for xq in x_queries]
    )


def lwr_loocv_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Compute Leave-One-Out Cross-Validation (LOOCV) predictions for LWR."""
    n = len(x_train)
    preds = np.empty(n, dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X_sub = build_design_matrix(x_train[mask])
        preds[i] = lwr_predict_point(X_sub, x_train[mask], y_train[mask], float(x_train[i]), tau)
    return preds


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MSE, RMSE, MAE, and R^2 score."""
    residuals = y_true - y_pred
    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residuals)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def plot_original_data(x: np.ndarray, y: np.ndarray, save_path: Path) -> None:
    """Plot and save visualization of the original preprocessed data points."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, color="#1f77b4", alpha=0.8, edgecolors="white", linewidth=0.5, s=45, label="Observed Data")
    ax.set_title("Q1: Original Numerical Dataset Visualization", fontsize=13, fontweight="bold")
    ax.set_xlabel("Input Feature (x)", fontsize=11)
    ax.set_ylabel("Target Value (y)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_tau_subplots(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_grid: np.ndarray,
    grid_predictions: dict[float, np.ndarray],
    metrics_by_tau: dict[float, dict[str, float]],
    save_path: Path,
) -> None:
    """Plot original data and fitted LWR regression curves for each tau in subplots."""
    taus = list(grid_predictions.keys())
    n_taus = len(taus)
    cols = 2
    rows = (n_taus + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.2 * rows), sharex=True, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    colors = ["#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]

    for idx, tau in enumerate(taus):
        ax = axes_flat[idx]
        m = metrics_by_tau[tau]
        ax.scatter(x_train, y_train, color="#1f77b4", alpha=0.55, s=28, label="Data Points")
        ax.plot(
            x_grid,
            grid_predictions[tau],
            color=colors[idx % len(colors)],
            linewidth=2.3,
            label=f"LWR Curve (tau={tau})",
        )
        ax.set_title(
            f"Bandwidth tau = {tau} | RMSE = {m['RMSE']:.3f}, R² = {m['R2']:.3f}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=9)

    for j in range(n_taus, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        "Locally Weighted Regression (LWR): Effect of Bandwidth Parameter (tau)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_tau_overlay(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_grid: np.ndarray,
    grid_predictions: dict[float, np.ndarray],
    save_path: Path,
) -> None:
    """Overlay LWR regression curves for all tau values on a single plot."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(x_train, y_train, color="#4a4a4a", alpha=0.45, s=32, label="Original Data")

    palette = ["#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    for idx, (tau, y_curve) in enumerate(grid_predictions.items()):
        ax.plot(
            x_grid,
            y_curve,
            color=palette[idx % len(palette)],
            linewidth=2.2,
            label=f"tau = {tau}",
        )

    ax.set_title("Comparison of LWR Regression Curves Across Bandwidth Values (tau)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Input Feature (x)", fontsize=11)
    ax.set_ylabel("Target Value (y)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Bandwidth", loc="best")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    create_sample_dataset_if_missing(DATA_PATH)

    # Task 1 & 2: Load and preprocess dataset
    _, x_train, y_train = load_and_preprocess_dataset(DATA_PATH)

    # Save original data visualization (Task 6)
    orig_plot_path = OUTPUT_DIR / "q1_original_data.png"
    plot_original_data(x_train, y_train, orig_plot_path)

    # Task 4 & 5: Predict at specific query points and across a smooth grid for multiple tau values
    tau_values = [0.1, 0.3, 0.8, 2.0, 10.0]
    query_points = np.array([1.5, 3.0, 5.0, 7.5, 9.0])
    x_grid = np.linspace(float(x_train.min()), float(x_train.max()), 300)

    print("\n" + "=" * 70)
    print("TASK 4: PREDICTIONS FOR SELECTED INPUT QUERY POINTS")
    print("=" * 70)
    query_table = {"x_query": query_points}
    grid_predictions: dict[float, np.ndarray] = {}
    metrics_by_tau: dict[float, dict[str, float]] = {}

    for tau in tau_values:
        query_preds = lwr_predict(x_train, y_train, query_points, tau)
        train_preds = lwr_predict(x_train, y_train, x_train, tau)
        grid_preds = lwr_predict(x_train, y_train, x_grid, tau)

        query_table[f"tau={tau}"] = np.round(query_preds, 4)
        grid_predictions[tau] = grid_preds
        metrics_by_tau[tau] = compute_regression_metrics(y_train, train_preds)

    query_df = pd.DataFrame(query_table)
    print(query_df.to_string(index=False))

    print("\n" + "=" * 70)
    print("TASK 5 & 7: BANDWIDTH (tau) COMPARISON METRICS ON TRAINING DATA")
    print("=" * 70)
    comparison_rows = []
    for tau, m in metrics_by_tau.items():
        loocv_preds = lwr_loocv_predict(x_train, y_train, tau)
        loocv_m = compute_regression_metrics(y_train, loocv_preds)
        # Second-difference roughness metric on the fitted grid curve
        curve = grid_predictions[tau]
        roughness = float(np.mean(np.abs(np.diff(curve, n=2))))
        comparison_rows.append(
            {
                "tau": tau,
                "Train_MSE": round(m["MSE"], 4),
                "Train_RMSE": round(m["RMSE"], 4),
                "Train_R2": round(m["R2"], 4),
                "LOOCV_RMSE": round(loocv_m["RMSE"], 4),
                "LOOCV_R2": round(loocv_m["R2"], 4),
                "Curve_Roughness": round(roughness, 5),
            }
        )
    comparison_df = pd.DataFrame(comparison_rows)
    print(comparison_df.to_string(index=False))

    # Task 6: Plot regression curves
    subplot_path = OUTPUT_DIR / "q1_lwr_tau_comparison.png"
    overlay_path = OUTPUT_DIR / "q1_lwr_overlay.png"
    plot_tau_subplots(x_train, y_train, x_grid, grid_predictions, metrics_by_tau, subplot_path)
    plot_tau_overlay(x_train, y_train, x_grid, grid_predictions, overlay_path)

    print("\nSaved visualizations:")
    print(f"  - {orig_plot_path}")
    print(f"  - {subplot_path}")
    print(f"  - {overlay_path}")


if __name__ == "__main__":
    main()
