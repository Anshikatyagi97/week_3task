from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

# 1. Load data
iris = load_iris()
X = iris.data

# 2. Run PCA to get 2 components
pca = PCA(n_components=2)
pca.fit(X)

# 3. Retrieve the explained variance ratio array
variance_ratio = pca.explained_variance_ratio_

# 4. Display results cleanly
print("--- Explained Variance Analysis ---")
print(f"Component 1 captures: {variance_ratio[0]:.4f} ({variance_ratio[0]*100:.2f}%) of data variance")
print(f"Component 2 captures: {variance_ratio[1]:.4f} ({variance_ratio[1]*100:.2f}%) of data variance")

# Calculate the total variance retained
total_variance = sum(variance_ratio)
print(f"\nTotal variance retained in 2D space: {total_variance:.4f} ({total_variance*100:.2f}%)")
