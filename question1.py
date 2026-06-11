import sys
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris

try:
    print("Loading Iris dataset...")
    iris = load_iris()
    X = iris.data

    print("Running K-Means algorithm (this should take less than a second)...")
    # max_iter=100 ensures the code finishes rapidly if stuck
    model = KMeans(n_clusters=3, max_iter=100, random_state=42, n_init="auto")
    model.fit(X)

    centers = model.cluster_centers_

    print("\n--- Final Cluster Centers ---")
    for i, center in enumerate(centers):
        formatted_center = [round(num, 3) for num in center]
        print(f"Cluster {i+1} Center: {formatted_center}")

except KeyboardInterrupt:
    print("\n[Error] The program was forced to stop manually.")
    sys.exit(1)
 