
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris

try:
    print("Loading Iris dataset...")
    iris = load_iris()
    X = iris.data  # Features: Sepal length, Sepal width, Petal length, Petal width

    print("Running K-Means clustering (k=3)...")
    # Setting n_init=10 explicitly to avoid version warnings and ensure stable convergence
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    y_kmeans = kmeans.fit_predict(X)

    print("Generating plot...")
    plt.figure(figsize=(8, 6))

    # Plot the data points colored by their assigned cluster
    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=y_kmeans,
        s=50,
        cmap="viridis",
        edgecolors="k",
        label="Data Points",
    )

    # Plot the calculated centroids (cluster centers)
    plt.scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        s=200,
        c="red",
        marker="X",
        label="Centroids",
    )

    # Add titles and axis labels
    plt.title("K-Means Clustering on Iris Dataset (k=3)")
    plt.xlabel(iris.feature_names[0].title())  # Sepal Length (cm)
    plt.ylabel(iris.feature_names[1].title())  # Sepal Width (cm)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    # Save a copy automatically in case the interactive window gets blocked
    plt.savefig("iris_kmeans_output.png", dpi=300, bbox_inches="tight")
    print("✓ Success: Plot saved locally as 'iris_kmeans_output.png'")

    # Display the plot window
    print("Opening display window... (Close the window to finish execution)")
    plt.show()

except KeyboardInterrupt:
    print("\n[Warning] Execution was interrupted by the user or window closure.")
finally:
    # Safely clean up and close figures to release memory
    plt.close("all")
    print("Process finished safely.")


