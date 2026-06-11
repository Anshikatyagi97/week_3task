import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA


def run_pca_assignment():
    try:
        print("Loading Iris dataset...")
        iris = load_iris()
        X = iris.data
        y = iris.target

        print("Applying PCA to reduce dimensions from 4D to 2D...")
        # Initialize PCA to retain 2 principal components
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X)

        # Print captured variance information to the console
        variance_ratio = pca.explained_variance_ratio_
        print("\n--- PCA Results Summary ---")
        print(f"Principal Component 1 explains: {variance_ratio[0]*100:.2f}% variance")
        print(f"Principal Component 2 explains: {variance_ratio[1]*100:.2f}% variance")
        print(f"Total variance retained: {np.sum(variance_ratio)*100:.2f}%\n")

        print("Generating PCA scatter plot...")
        plt.figure(figsize=(8, 6))

        # Create scatter plot colored by the true species labels
        scatter = plt.scatter(
            X_pca[:, 0],
            X_pca[:, 1],
            c=y,
            cmap="plasma",
            s=60,
            edgecolors="k",
            alpha=0.85,
        )

        # Set labels using target names from the dataset
        handles, _ = scatter.legend_elements()
        plt.legend(handles, iris.target_names.tolist(), title="Species")

        # Layout titles and labels
        plt.title("PCA Dimensionality Reduction (Iris Dataset)", fontsize=14)
        plt.xlabel("Principal Component 1", fontsize=11)
        plt.ylabel("Principal Component 2", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.5)

        # Automatically save output image to prevent window lockups
        output_filename = "iris_pca_output.png"
        plt.savefig(output_filename, dpi=300, bbox_inches="tight")
        print(f"✓ Success: Plot saved locally as '{output_filename}'")

        # Open the rendering display
        print("Opening display window... (Close the window to finish execution)")
        plt.show()

    except KeyboardInterrupt:
        print("\n[Warning] Execution stopped safely by the user.")
    finally:
        plt.close("all")
        print("Process finished safely.")


if __name__ == "__main__":
    run_pca_assignment()
