import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

# 1. Load the Iris dataset
iris = load_iris()
X = iris.data

# 2. Initialize PCA to reduce data from 4 dimensions to 2 dimensions
pca = PCA(n_components=2)

# 3. Fit the model and transform the dataset
X_pca = pca.fit_transform(X)

# 4. Print the shape changes and a preview of the new 2D data
print("Original dataset shape:", X.shape)
print("Reduced dataset shape: ", X_pca.shape)
print("\n--- Preview of first 5 samples in 2D space ---")

for i in range(5):
    # Rounding coordinates to 4 decimal places for clean formatting
    formatted_coords = [round(num, 4) for num in X_pca[i]]
    print(f"Sample {i+1}: {formatted_coords}")
