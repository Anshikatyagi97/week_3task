import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris

# 1. Prepare data and run K-Means
iris = load_iris()
X = iris.data

model = KMeans(n_clusters=3, random_state=42, n_init="auto")
cluster_labels = model.fit_predict(X)
centers = model.cluster_centers_

# 2. Create the plot
plt.figure(figsize=(8, 5))

# Plot the data points, colored by their assigned cluster
scatter = plt.scatter(
    X[:, 0], X[:, 1], c=cluster_labels, cmap="viridis", s=50, alpha=0.8
)

# Plot the cluster centers as big red 'X' marks
plt.scatter(
    centers[:, 0],
    centers[:, 1],
    c="red",
    marker="X",
    s=200,
    label="Cluster Centers",
)

# Add titles and labels to make it professional
plt.title("Iris Dataset: K-Means Clustering Results")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Sepal Width (cm)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)

# 3. Display the visualization
print("Displaying the cluster plot window...")
plt.show()
