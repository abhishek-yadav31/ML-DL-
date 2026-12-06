"""
Assignment 2 - Q3: Classification Using Decision Tree Algorithm
---------------------------------------------------------------
Demonstrates Decision Tree classification on the Breast Cancer Wisconsin
dataset: loads and explores features/targets, splits into train/test sets,
trains a DecisionTreeClassifier, visualizes the tree, evaluates accuracy,
confusion matrix, and classification report, and classifies a new sample.
"""

import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"


def plot_decision_tree_diagram(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    save_path: Path,
) -> None:
    """Render and save a high-resolution visualization of the Decision Tree."""
    fig, ax = plt.subplots(figsize=(22, 11))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=9,
        impurity=True,
        proportion=False,
        ax=ax,
    )
    ax.set_title(
        f"Q3: Decision Tree Classifier on Breast Cancer Dataset (max_depth={clf.get_depth()}, leaves={clf.get_n_leaves()})",
        fontsize=15,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_evaluation_summary(
    cm: np.ndarray,
    class_names: list[str],
    feature_names: list[str],
    importances: np.ndarray,
    test_accuracy: float,
    save_path: Path,
) -> None:
    """Plot confusion matrix heatmap and top feature importances."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # 1. Confusion Matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
    axes[0].set_title(f"Confusion Matrix (Test Accuracy = {test_accuracy:.4f})", fontsize=12, fontweight="bold")

    # 2. Top-10 Feature Importances
    non_zero_idx = np.where(importances > 0)[0]
    order = non_zero_idx[np.argsort(importances[non_zero_idx])]
    if len(order) > 10:
        order = order[-10:]

    top_names = [feature_names[i] for i in order]
    top_vals = importances[order]

    axes[1].barh(top_names, top_vals, color="#2ca02c", alpha=0.85)
    axes[1].set_title("Decision Tree Feature Importances", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Gini Importance")
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.suptitle("Q3: Decision Tree Evaluation — Breast Cancer Dataset", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load the Breast Cancer dataset
    data = load_breast_cancer(as_frame=True)
    X: pd.DataFrame = data.data
    y: pd.Series = data.target
    feature_names = [str(f) for f in data.feature_names]
    class_names = [str(c) for c in data.target_names]  # ['malignant', 'benign']

    print("=" * 72)
    print("Q3: CLASSIFICATION USING DECISION TREE (BREAST CANCER DATASET)")
    print("=" * 72)

    # 2. Explore features and target classes
    print(f"Dataset shape         : {X.shape} ({X.shape[0]} samples, {X.shape[1]} features)")
    print(f"Missing values        : {int(X.isna().sum().sum())}")
    print(f"Target classes        : {dict(enumerate(class_names))}")
    class_counts = y.value_counts().sort_index()
    for cls_idx, count in class_counts.items():
        print(f"  Class {cls_idx} ({class_names[cls_idx]:>9}): {count} samples ({count / len(y) * 100:.1f}%)")

    print("\nFirst 10 features (summary statistics):")
    print(X.iloc[:, :10].describe().T[["mean", "std", "min", "max"]].round(4).to_string())

    # 3. Split dataset into training and testing sets (80/20 stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\nTraining set size     : {X_train.shape[0]}")
    print(f"Testing set size      : {X_test.shape[0]}")

    # 4 & 5. Build and train Decision Tree classifier (max_depth=4 to avoid overfitting & keep tree readable)
    clf = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
    clf.fit(X_train, y_train)

    # 6. Visualize the generated decision tree (image + text rules)
    tree_plot_path = OUTPUT_DIR / "q3_decision_tree.png"
    plot_decision_tree_diagram(clf, feature_names, class_names, tree_plot_path)
    print("\n" + "-" * 72)
    print("LEARNED DECISION TREE RULES (TEXT SUMMARY)")
    print("-" * 72)
    print(export_text(clf, feature_names=feature_names))

    # 7. Evaluate using accuracy, confusion matrix, and classification report
    y_train_pred = clf.predict(X_train)
    y_test_pred = clf.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    cm = confusion_matrix(y_test, y_test_pred)

    print("-" * 72)
    print("MODEL EVALUATION METRICS")
    print("-" * 72)
    print(f"Train Accuracy        : {train_acc:.4f} ({train_acc * 100:.2f}%)")
    print(f"Test Accuracy         : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"Tree Depth / Leaves   : depth={clf.get_depth()}, leaves={clf.get_n_leaves()}")

    print("\nConfusion Matrix (rows=Actual, cols=Predicted):")
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual_{c}" for c in class_names],
        columns=[f"Pred_{c}" for c in class_names],
    )
    print(cm_df.to_string())

    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred, target_names=class_names, digits=4))

    eval_plot_path = OUTPUT_DIR / "q3_evaluation.png"
    plot_evaluation_summary(
        cm=cm,
        class_names=class_names,
        feature_names=feature_names,
        importances=clf.feature_importances_,
        test_accuracy=test_acc,
        save_path=eval_plot_path,
    )

    # 8. Classify a new unseen sample and display its predicted class
    # Construct a realistic new sample using representative feature measurements
    new_sample_dict = {
        "mean radius": 13.5,
        "mean texture": 18.2,
        "mean perimeter": 87.5,
        "mean area": 560.0,
        "mean smoothness": 0.095,
        "mean compactness": 0.088,
        "mean concavity": 0.055,
        "mean concave points": 0.032,
        "mean symmetry": 0.178,
        "mean fractal dimension": 0.061,
        "radius error": 0.32,
        "texture error": 1.15,
        "perimeter error": 2.20,
        "area error": 26.5,
        "smoothness error": 0.0065,
        "compactness error": 0.020,
        "concavity error": 0.022,
        "concave points error": 0.009,
        "symmetry error": 0.019,
        "fractal dimension error": 0.0032,
        "worst radius": 15.1,
        "worst texture": 23.4,
        "worst perimeter": 98.0,
        "worst area": 695.0,
        "worst smoothness": 0.128,
        "worst compactness": 0.210,
        "worst concavity": 0.190,
        "worst concave points": 0.092,
        "worst symmetry": 0.275,
        "worst fractal dimension": 0.079,
    }
    new_sample_df = pd.DataFrame([new_sample_dict], columns=X.columns)
    pred_idx = int(clf.predict(new_sample_df)[0])
    pred_proba = clf.predict_proba(new_sample_df)[0]

    print("-" * 72)
    print("TASK 8: NEW SAMPLE PREDICTION")
    print("-" * 72)
    print("Key new sample measurements:")
    for key in ["mean radius", "mean area", "worst radius", "worst perimeter", "worst concave points"]:
        print(f"  {key:<22}: {new_sample_dict[key]}")
    print(f"\nPredicted Class Index : {pred_idx}")
    print(f"Predicted Class Label : {class_names[pred_idx]}")
    print(
        f"Class Probabilities   : {class_names[0]}={pred_proba[0]:.4f}, "
        f"{class_names[1]}={pred_proba[1]:.4f}"
    )

    print("\nSaved visualizations:")
    print(f"  - {tree_plot_path}")
    print(f"  - {eval_plot_path}")


if __name__ == "__main__":
    main()
