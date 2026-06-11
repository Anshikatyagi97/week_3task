import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix


def run_iris_final_project():
    try:
        print("====== Mini Project 3: Iris Flower Clustering ====== \n")

        # 1. Load Dataset
        print("[Step 1] Loading Iris dataset...")
        iris = load_iris()
        X = iris.data
        y_true = iris.target

        # 2. Apply K-Means (k=3)
        print("[Step 2] Applying K-Means clustering (k=3)...")
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        y_pred = kmeans.fit_predict(X)

        # 3. Apply PCA for Visualization
        print("[Step 3] Reducing dimensions using PCA for visualization...")
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X)

        # 4. Map K-Means Cluster Labels to True Labels
        # Because K-Means assigns cluster numbers randomly (0, 1, 2), we remap them
        # to match the actual species labels for a valid comparison matrix.
        print("[Step 4] Aligning cluster indexes with true labels...")
        labels_mapped = np.zeros_like(y_pred)
        for i in range(3):
            # Find the most frequent true label in each calculated cluster
            mask = y_pred == i
            if np.any(mask):
                labels_mapped[mask] = np.bincount(y_true[mask]).argmax()

        # 5. Print Performance Evaluation Metrics
        print("\n=== CLASSIFICATION REPORT ===")
        print(classification_report(y_true, labels_mapped, target_names=iris.target_names))

        # 6. Generate Plots
        print("[Step 5] Plotting evaluation figures...")
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Plot A: PCA Scatter Plot with K-Means Predicted Clusters
        axes[0].scatter(
            X_pca[:, 0],
            X_pca[:, 1],
            c=labels_mapped,
            cmap="viridis",
            s=60,
            edgecolors="k",
            alpha=0.85,
        )
        # Plot K-Means centroids projected into the same PCA space
        centroids_pca = pca.transform(kmeans.cluster_centers_)
        axes[0].scatter(
            centroids_pca[:, 0],
            centroids_pca[:, 1],
            s=250,
            c="red",
            marker="X",
            label="Centroids",
        )
        axes[0].set_title("K-Means Clusters Projected on 2D PCA Space", fontsize=12)
        axes[0].set_xlabel("Principal Component 1")
        axes[0].set_ylabel("Principal Component 2")
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].legend()

        # Plot B: Confusion Matrix Heatmap (True Labels vs Predicted)
        cm = confusion_matrix(y_true, labels_mapped)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=iris.target_names,
            yticklabels=iris.target_names,
            ax=axes[1],
            cbar=False,
            annot_kws={"size": 14, "weight": "bold"},
        )
        axes[1].set_title("Confusion Matrix: True vs Predicted", fontsize=12)
        axes[1].set_xlabel("Predicted Species Label", fontsize=11)
        axes[1].set_ylabel("Actual Ground Truth Label", fontsize=11)

        # Save and Output
        plt.tight_layout()
        output_img = "iris_final_project_results.png"
        plt.savefig(output_img, dpi=300)
        print(f"\n✓ Success: Figures saved locally as '{output_img}'")

        print("\nOpening graphics window... (Close the window to complete process)")
        plt.show()

    except KeyboardInterrupt:
        print("\n[Warning] Program closed early by user.")
    finally:
        plt.close("all")
        print("\n🎯 Skill Gain: Unsupervised ML + Visualization complete!")


if __name__ == "__main__":
    run_iris_final_project()
