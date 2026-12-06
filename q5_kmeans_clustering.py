"""
Assignment 2 - Q5: Clustering Using K-Means Algorithm
-----------------------------------------------------
Applies K-Means clustering (k=2) to the Wisconsin Breast Cancer dataset:
performs preprocessing and feature scaling, identifies and displays cluster
centroids (scaled and original units), visualizes clusters vs actual diagnosis
in 2D PCA space, and analyzes performance with both intrinsic and external
clustering evaluation metrics.
"""

import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"


def align_clusters_to_labels(cluster_labels: np.ndarray, true_labels: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """
    Map unsupervised cluster IDs to actual class labels using majority voting
    so cluster assignments can be directly compared with diagnosis labels.
    """
    mapping: dict[int, int] = {}
    for cid in np.unique(cluster_labels):
        mask = cluster_labels == cid
        counts = np.bincount(true_labels[mask])
        mapping[int(cid)] = int(np.argmax(counts))
    aligned = np.array([mapping[int(c)] for c in cluster_labels])
    return aligned, mapping


def plot_2d_clusters_vs_actual(
    X_pca: np.ndarray,
    centroids_pca: np.ndarray,
    cluster_labels: np.ndarray,
    true_labels: np.ndarray,
    cluster_mapping: dict[int, int],
    class_names: list[str],
    explained_var: np.ndarray,
    sil_score: float,
    ari_score: float,
    save_path: Path,
) -> None:
    """Plot 2D PCA representation of K-Means clusters alongside actual diagnosis labels."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharex=True, sharey=True)

    # Left: K-Means Clusters + Centroids
    ax0 = axes[0]
    cluster_colors = ["#d62728", "#1f77b4"]
    for cid in sorted(np.unique(cluster_labels)):
        mask = cluster_labels == cid
        mapped_name = class_names[cluster_mapping[int(cid)]]
        ax0.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            color=cluster_colors[int(cid) % len(cluster_colors)],
            alpha=0.7,
            s=36,
            edgecolors="white",
            linewidth=0.4,
            label=f"Cluster {cid} (mostly {mapped_name}, n={int(mask.sum())})",
        )
    ax0.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        marker="X",
        s=260,
        c="gold",
        edgecolors="black",
        linewidth=1.5,
        zorder=5,
        label="Cluster Centroids",
    )
    for cid in range(len(centroids_pca)):
        ax0.annotate(
            f"C{cid}",
            (centroids_pca[cid, 0], centroids_pca[cid, 1]),
            textcoords="offset points",
            xytext=(8, 8),
            fontweight="bold",
            fontsize=11,
        )

    ax0.set_title(
        f"K-Means Clustering (k=2)\nSilhouette = {sil_score:.4f}",
        fontsize=12,
        fontweight="bold",
    )
    ax0.set_xlabel(f"PC1 ({explained_var[0] * 100:.2f}% variance)")
    ax0.set_ylabel(f"PC2 ({explained_var[1] * 100:.2f}% variance)")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="best", fontsize=9)

    # Right: Actual Diagnosis Labels
    ax1 = axes[1]
    actual_colors = ["#d62728", "#2ca02c"]
    for cls_idx in sorted(np.unique(true_labels)):
        mask = true_labels == cls_idx
        ax1.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            color=actual_colors[int(cls_idx) % len(actual_colors)],
            alpha=0.7,
            s=36,
            edgecolors="white",
            linewidth=0.4,
            label=f"{class_names[int(cls_idx)]} (n={int(mask.sum())})",
        )
    ax1.set_title(
        f"Actual Diagnosis Labels\nAdjusted Rand Index (ARI) = {ari_score:.4f}",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_xlabel(f"PC1 ({explained_var[0] * 100:.2f}% variance)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best", fontsize=9)

    fig.suptitle(
        "Q5: K-Means Clustering vs Actual Diagnosis (Wisconsin Breast Cancer — 2D PCA)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_cluster_comparison(
    cm: np.ndarray,
    class_names: list[str],
    aligned_acc: float,
    centroids_scaled_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """Plot aligned confusion matrix and top standardized centroid feature differences."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # 1. Confusion Matrix (Aligned Clusters vs Actual Diagnosis)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=axes[0], cmap="Purples", colorbar=False, values_format="d")
    axes[0].set_title(
        f"Aligned Cluster vs Actual Labels\n(Cluster Purity / Accuracy = {aligned_acc * 100:.2f}%)",
        fontsize=11.5,
        fontweight="bold",
    )

    # 2. Top 10 features with largest centroid separation in standardized space
    diff = (centroids_scaled_df.loc["Cluster 0"] - centroids_scaled_df.loc["Cluster 1"]).abs()
    top_feats = diff.sort_values(ascending=True).tail(10).index.tolist()
    y_pos = np.arange(len(top_feats))
    height = 0.36

    axes[1].barh(
        y_pos - height / 2,
        centroids_scaled_df.loc["Cluster 0", top_feats],
        height=height,
        label="Cluster 0 Centroid",
        color="#d62728",
        alpha=0.85,
    )
    axes[1].barh(
        y_pos + height / 2,
        centroids_scaled_df.loc["Cluster 1", top_feats],
        height=height,
        label="Cluster 1 Centroid",
        color="#1f77b4",
        alpha=0.85,
    )
    axes[1].axvline(0.0, color="black", linewidth=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(top_feats)
    axes[1].set_xlabel("Standardized Centroid Coordinate (z-score)")
    axes[1].set_title("Top 10 Features Separating Cluster Centroids", fontsize=11.5, fontweight="bold")
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)

    fig.suptitle("Q5: K-Means Cluster Comparison & Centroid Profile Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Wisconsin Breast Cancer dataset
    data = load_breast_cancer(as_frame=True)
    X_df: pd.DataFrame = data.data
    y_true: np.ndarray = data.target.to_numpy()
    feature_names = [str(f) for f in data.feature_names]
    class_names = [str(c) for c in data.target_names]  # ['malignant', 'benign']

    print("=" * 74)
    print("Q5: CLUSTERING USING K-MEANS (WISCONSIN BREAST CANCER DATASET)")
    print("=" * 74)
    print(f"Dataset shape         : {X_df.shape} ({X_df.shape[0]} samples, {X_df.shape[1]} features)")
    print(f"Missing values        : {int(X_df.isna().sum().sum())}")
    print(f"Duplicate rows        : {int(X_df.duplicated().sum())}")
    print(
        f"Actual class counts   : {class_names[0]}={(y_true == 0).sum()}, "
        f"{class_names[1]}={(y_true == 1).sum()}"
    )

    # 2. Data preprocessing and feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df)
    print("\nFeature scaling       : StandardScaler applied (mean ~ 0.0, std ~ 1.0 across 30 features)")

    # 3 & 4. Apply K-Means clustering with k=2 clusters
    kmeans = KMeans(n_clusters=2, init="k-means++", n_init=20, random_state=42)
    cluster_labels = kmeans.fit_predict(X_scaled)

    cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
    print("\n" + "-" * 74)
    print("CLUSTER ASSIGNMENTS (k = 2)")
    print("-" * 74)
    for cid, cnt in cluster_counts.items():
        print(f"  Cluster {cid}           : {cnt} samples ({cnt / len(cluster_labels) * 100:.2f}%)")
    print(f"  First 20 assignments: {cluster_labels[:20].tolist()}")

    # 5. Identify and display cluster centroids (scaled & original units)
    centroids_scaled = kmeans.cluster_centers_
    centroids_orig = scaler.inverse_transform(centroids_scaled)

    centroids_scaled_df = pd.DataFrame(
        centroids_scaled,
        index=["Cluster 0", "Cluster 1"],
        columns=feature_names,
    )
    centroids_orig_df = pd.DataFrame(
        centroids_orig,
        index=["Cluster 0", "Cluster 1"],
        columns=feature_names,
    )

    sep_order = (centroids_scaled_df.loc["Cluster 0"] - centroids_scaled_df.loc["Cluster 1"]).abs().sort_values(ascending=False)
    top_8_features = sep_order.head(8).index.tolist()

    print("\n" + "-" * 74)
    print("CLUSTER CENTROIDS (TOP 8 MOST SEPARATING FEATURES)")
    print("-" * 74)
    print("In Standardized (z-score) Space:")
    print(centroids_scaled_df[top_8_features].T.round(4).to_string())
    print("\nIn Original Feature Units:")
    print(centroids_orig_df[top_8_features].T.round(4).to_string())

    # 6. 2D PCA representation for visualization
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    centroids_pca = pca.transform(centroids_scaled)
    print(
        f"\n2D PCA variance ratio : PC1={pca.explained_variance_ratio_[0] * 100:.2f}%, "
        f"PC2={pca.explained_variance_ratio_[1] * 100:.2f}% "
        f"(Total={pca.explained_variance_ratio_.sum() * 100:.2f}%)"
    )

    # 7. Compare generated clusters with actual diagnosis labels
    aligned_preds, cluster_mapping = align_clusters_to_labels(cluster_labels, y_true)
    cross_tab = pd.crosstab(
        pd.Series([class_names[i] for i in y_true], name="Actual_Diagnosis"),
        pd.Series([f"Cluster_{c}" for c in cluster_labels], name="KMeans_Cluster"),
        margins=True,
    )
    print("\n" + "-" * 74)
    print("CLUSTER VS ACTUAL DIAGNOSIS COMPARISON")
    print("-" * 74)
    print(cross_tab.to_string())
    print("\nMajority-vote cluster mapping:")
    for cid, cls_idx in cluster_mapping.items():
        print(f"  Cluster {cid} -> {class_names[cls_idx]} (label {cls_idx})")

    # 8. Analyze clustering performance using intrinsic & external evaluation metrics
    inertia = float(kmeans.inertia_)
    sil = float(silhouette_score(X_scaled, cluster_labels))
    db_index = float(davies_bouldin_score(X_scaled, cluster_labels))
    ch_index = float(calinski_harabasz_score(X_scaled, cluster_labels))

    ari = float(adjusted_rand_score(y_true, cluster_labels))
    nmi = float(normalized_mutual_info_score(y_true, cluster_labels))
    homog, comp, v_meas = homogeneity_completeness_v_measure(y_true, cluster_labels)
    aligned_acc = float(accuracy_score(y_true, aligned_preds))
    cm = confusion_matrix(y_true, aligned_preds)

    print("\n" + "-" * 74)
    print("CLUSTERING PERFORMANCE ANALYSIS")
    print("-" * 74)
    print("Unsupervised (Intrinsic) Metrics:")
    print(f"  Inertia (WCSS)             : {inertia:.2f}")
    print(f"  Silhouette Score           : {sil:.4f}   (range [-1, 1], higher is better)")
    print(f"  Davies-Bouldin Index       : {db_index:.4f}   (lower is better)")
    print(f"  Calinski-Harabasz Index    : {ch_index:.2f}  (higher is better)")

    print("\nExternal Agreement with Actual Diagnosis Labels:")
    print(f"  Adjusted Rand Index (ARI)  : {ari:.4f}")
    print(f"  Normalized Mutual Info(NMI): {nmi:.4f}")
    print(f"  Homogeneity / Completeness : {homog:.4f} / {comp:.4f}")
    print(f"  V-Measure                  : {v_meas:.4f}")
    print(f"  Cluster Purity / Accuracy  : {aligned_acc:.4f} ({aligned_acc * 100:.2f}%)")

    # Save visualizations
    pca_plot_path = OUTPUT_DIR / "q5_kmeans_clusters.png"
    comp_plot_path = OUTPUT_DIR / "q5_cluster_analysis.png"

    plot_2d_clusters_vs_actual(
        X_pca=X_pca,
        centroids_pca=centroids_pca,
        cluster_labels=cluster_labels,
        true_labels=y_true,
        cluster_mapping=cluster_mapping,
        class_names=class_names,
        explained_var=pca.explained_variance_ratio_,
        sil_score=sil,
        ari_score=ari,
        save_path=pca_plot_path,
    )
    plot_cluster_comparison(
        cm=cm,
        class_names=class_names,
        aligned_acc=aligned_acc,
        centroids_scaled_df=centroids_scaled_df,
        save_path=comp_plot_path,
    )

    print("\nSaved visualizations:")
    print(f"  - {pca_plot_path}")
    print(f"  - {comp_plot_path}")


if __name__ == "__main__":
    main()
