"""
Assignment 2 - Q4: Classification Using Naive Bayes Algorithm
-------------------------------------------------------------
Implements a Gaussian Naive Bayes classifier from scratch (and verifies against
scikit-learn's GaussianNB) on the Olivetti Faces dataset: loads and preprocesses
64x64 face images, splits stratified train/test sets, evaluates raw-pixel and
PCA-preprocessed Naive Bayes classifiers, prints actual vs predicted labels,
and saves face prediction grid visualizations.
"""

import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "olivetti_faces.npz"
OUTPUT_DIR = BASE_DIR / "outputs"


class GaussianNaiveBayes:
    """From-scratch Gaussian Naive Bayes classifier using log-probabilities."""

    def __init__(self, var_smoothing: float = 1e-2) -> None:
        self.var_smoothing = var_smoothing
        self.classes_: np.ndarray | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.theta_: np.ndarray | None = None
        self.var_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        self.theta_ = np.zeros((n_classes, n_features), dtype=np.float64)
        self.var_ = np.zeros((n_classes, n_features), dtype=np.float64)
        self.class_log_prior_ = np.zeros(n_classes, dtype=np.float64)

        # Match scikit-learn's variance smoothing scaled by max feature variance
        epsilon = self.var_smoothing * float(np.var(X, axis=0).max())

        for idx, cls in enumerate(self.classes_):
            X_c = X[y == cls]
            self.theta_[idx] = X_c.mean(axis=0)
            self.var_[idx] = X_c.var(axis=0) + epsilon
            self.class_log_prior_[idx] = np.log(len(X_c) / len(X))

        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None and self.theta_ is not None
        assert self.var_ is not None and self.class_log_prior_ is not None

        joint_log_likelihood = np.zeros((X.shape[0], len(self.classes_)), dtype=np.float64)
        for idx in range(len(self.classes_)):
            mean = self.theta_[idx]
            var = self.var_[idx]
            log_prob = -0.5 * np.sum(np.log(2.0 * np.pi * var))
            log_prob = log_prob - 0.5 * np.sum(((X - mean) ** 2) / var, axis=1)
            joint_log_likelihood[:, idx] = self.class_log_prior_[idx] + log_prob
        return joint_log_likelihood

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        jll = self._joint_log_likelihood(np.asarray(X, dtype=np.float64))
        return self.classes_[np.argmax(jll, axis=1)]


def plot_sample_face_predictions(
    test_images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    accuracy: float,
    save_path: Path,
    n_samples: int = 12,
) -> None:
    """Display test face images with actual and predicted subject labels."""
    # Pick a balanced mix showing both correct predictions and any errors if present
    incorrect_idx = np.where(y_true != y_pred)[0]
    correct_idx = np.where(y_true == y_pred)[0]

    selected_idx: list[int] = []
    # Include up to 2 misclassified faces (if any) so inspection is informative
    selected_idx.extend(incorrect_idx[:2].tolist())
    remaining = n_samples - len(selected_idx)
    step = max(1, len(correct_idx) // max(1, remaining))
    selected_idx.extend(correct_idx[::step][:remaining].tolist())
    selected_idx = selected_idx[:n_samples]

    cols = 4
    rows = (len(selected_idx) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax_i, sample_i in enumerate(selected_idx):
        ax = axes_flat[ax_i]
        ax.imshow(test_images[sample_i], cmap="gray")
        actual_lbl = int(y_true[sample_i])
        pred_lbl = int(y_pred[sample_i])
        is_correct = actual_lbl == pred_lbl
        color = "#1b7837" if is_correct else "#d62728"
        status = "Correct" if is_correct else "Mismatch"
        ax.set_title(
            f"Actual: Subject {actual_lbl} | Pred: {pred_lbl}\n({status})",
            fontsize=10,
            fontweight="bold",
            color=color,
        )
        ax.axis("off")

    for j in range(len(selected_idx), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        f"Q4: Olivetti Faces — Naive Bayes Predictions (Test Accuracy = {accuracy * 100:.2f}%)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_accuracy_comparison(
    results: list[dict[str, float | str]],
    save_path: Path,
) -> None:
    """Plot accuracy comparison across Naive Bayes preprocessing pipelines."""
    names = [str(r["Model"]) for r in results]
    accs = [float(r["Test_Accuracy"]) * 100.0 for r in results]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(names, accs, color=colors[: len(names)], alpha=0.88, width=0.55)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Test Classification Accuracy (%)")
    ax.set_title("Q4: Gaussian Naive Bayes Performance on Olivetti Faces", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.5,
            f"{acc:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load the Olivetti Faces dataset
    dataset = np.load(DATA_PATH)
    images = dataset["images"]  # (400, 64, 64)
    X_raw = dataset["data"]     # (400, 4096)
    y = dataset["target"]       # (400,)

    print("=" * 72)
    print("Q4: CLASSIFICATION USING NAIVE BAYES (OLIVETTI FACES DATASET)")
    print("=" * 72)
    print(f"Images shape          : {images.shape}")
    print(f"Flattened data shape  : {X_raw.shape} ({X_raw.shape[1]} features per face)")
    print(f"Labels shape          : {y.shape} ({len(np.unique(y))} distinct subjects, 0..{int(y.max())})")
    print(f"Pixel intensity range : [{X_raw.min():.4f}, {X_raw.max():.4f}]")
    print(f"Missing values        : {int(np.isnan(X_raw).sum())}")

    # 2 & 3. Preprocess (per-image standardization + train/test split)
    # Per-image illumination normalization: zero mean and unit variance per face image
    row_means = X_raw.mean(axis=1, keepdims=True)
    row_stds = np.where(X_raw.std(axis=1, keepdims=True) > 0, X_raw.std(axis=1, keepdims=True), 1.0)
    X_norm = (X_raw - row_means) / row_stds

    indices = np.arange(len(y))
    X_train_raw, X_test_raw, y_train, y_test, idx_train, idx_test = train_test_split(
        X_raw, y, indices, test_size=0.20, random_state=42, stratify=y
    )
    X_train_norm = X_norm[idx_train]
    X_test_norm = X_norm[idx_test]
    test_images = images[idx_test]

    print(f"\nTraining samples      : {len(y_train)} (8 per subject)")
    print(f"Testing samples       : {len(y_test)} (2 per subject)")

    # 4, 5, 6, 7. Train and evaluate Naive Bayes classifiers
    # (a) Custom GaussianNaiveBayes on raw pixels
    custom_raw_nb = GaussianNaiveBayes(var_smoothing=1e-2)
    custom_raw_nb.fit(X_train_raw, y_train)
    pred_custom_raw = custom_raw_nb.predict(X_test_raw)
    acc_custom_raw = accuracy_score(y_test, pred_custom_raw)

    # Cross-check custom implementation against scikit-learn GaussianNB on raw pixels
    sk_raw_nb = GaussianNB(var_smoothing=1e-2)
    sk_raw_nb.fit(X_train_raw, y_train)
    pred_sk_raw = sk_raw_nb.predict(X_test_raw)
    match_rate = float(np.mean(pred_custom_raw == pred_sk_raw))

    # (b) Custom GaussianNaiveBayes on illumination-normalized faces
    custom_norm_nb = GaussianNaiveBayes(var_smoothing=1e-2)
    custom_norm_nb.fit(X_train_norm, y_train)
    pred_norm = custom_norm_nb.predict(X_test_norm)
    acc_norm = accuracy_score(y_test, pred_norm)

    # (c) StandardScaler + PCA (Eigenfaces, 80 orthogonal components) + Custom GaussianNaiveBayes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_norm)
    X_test_scaled = scaler.transform(X_test_norm)

    pca = PCA(n_components=80, whiten=True, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    pca_nb = GaussianNaiveBayes(var_smoothing=1e-2)
    pca_nb.fit(X_train_pca, y_train)
    pred_pca = pca_nb.predict(X_test_pca)
    acc_pca = accuracy_score(y_test, pred_pca)

    results = [
        {"Model": "Custom GNB (Raw Pixels)", "Train_Features": X_train_raw.shape[1], "Test_Accuracy": acc_custom_raw},
        {"Model": "Custom GNB (Normalized Faces)", "Train_Features": X_train_norm.shape[1], "Test_Accuracy": acc_norm},
        {"Model": "Custom GNB (PCA Eigenfaces=80)", "Train_Features": X_train_pca.shape[1], "Test_Accuracy": acc_pca},
    ]

    print("\n" + "-" * 72)
    print("NAIVE BAYES CLASSIFICATION RESULTS")
    print("-" * 72)
    print(f"Custom GNB vs sklearn.GaussianNB prediction agreement (raw): {match_rate * 100:.2f}%")
    print(f"PCA retained variance (80 components): {pca.explained_variance_ratio_.sum() * 100:.2f}%\n")
    res_df = pd.DataFrame(results)
    res_df["Test_Accuracy_%"] = (res_df["Test_Accuracy"] * 100.0).round(2)
    print(res_df[["Model", "Train_Features", "Test_Accuracy_%"]].to_string(index=False))

    # Use the highest-accuracy Naive Bayes predictions for detailed display
    best_preds = pred_pca
    best_acc = acc_pca

    print("\nSample Test Predictions (first 15 test faces, PCA + Custom GaussianNB):")
    sample_table = pd.DataFrame({
        "Test_Sample_Idx": np.arange(15),
        "Actual_Subject": y_test[:15],
        "Predicted_Subject": best_preds[:15],
        "Correct": y_test[:15] == best_preds[:15],
    })
    print(sample_table.to_string(index=False))

    print("\nMacro-averaged metrics (PCA + Custom GaussianNB across 40 subjects):")
    report_dict = classification_report(y_test, best_preds, output_dict=True, zero_division=0)
    print(f"  Accuracy        : {report_dict['accuracy']:.4f} ({report_dict['accuracy'] * 100:.2f}%)")
    print(f"  Macro Precision : {report_dict['macro avg']['precision']:.4f}")
    print(f"  Macro Recall    : {report_dict['macro avg']['recall']:.4f}")
    print(f"  Macro F1-Score  : {report_dict['macro avg']['f1-score']:.4f}")

    # 8. Display test face images with actual and predicted labels
    faces_plot_path = OUTPUT_DIR / "q4_sample_predictions.png"
    summary_plot_path = OUTPUT_DIR / "q4_naive_bayes_summary.png"

    plot_sample_face_predictions(
        test_images=test_images,
        y_true=y_test,
        y_pred=best_preds,
        accuracy=best_acc,
        save_path=faces_plot_path,
        n_samples=12,
    )
    plot_accuracy_comparison(results=results, save_path=summary_plot_path)

    print("\nSaved visualizations:")
    print(f"  - {faces_plot_path}")
    print(f"  - {summary_plot_path}")


if __name__ == "__main__":
    main()
