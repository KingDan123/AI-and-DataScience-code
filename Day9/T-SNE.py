import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

# =====================================================================
# STEP 0: Generate High-Dimensional Synthetic Data
# =====================================================================
np.random.seed(42)
X, y = make_blobs(n_samples=60, n_features=5, centers=3, cluster_std=0.8, random_state=42)
#show data
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='plasma', edgecolors='k', alpha=0.8)
plt.title("Original High-Dim Space (Raw 2D Slice)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
plt.scatter(X[:, 2], X[:, 3], c=y, cmap='plasma', edgecolors='k', alpha=0.8)
plt.title("Original High-Dim Space (Raw 2D Slice)")
plt.xlabel("Feature 3")
plt.ylabel("Feature 4")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
# =====================================================================
# STEP 1: Compute High-Dimensional Probabilities (P)
# =====================================================================
def compute_pairwise_distances(X):
    """Computes squared Euclidean distance matrix."""
    sum_X = np.sum(np.square(X), axis=1)
    D = np.add(np.add(-2 * np.dot(X, X.T), sum_X).T, sum_X)
    return np.maximum(D, 0)

def compute_high_dim_probabilities(X, sigma=1.0):
    """Computes the symmetric joint probability matrix P."""
    D = compute_pairwise_distances(X)
    
    # Compute conditional probabilities p_j|i using Gaussian distribution
    exp_D = np.exp(-D / (2 * (sigma ** 2)))
    np.fill_diagonal(exp_D, 0)  # Condition: p_i|i = 0
    
    row_sums = np.sum(exp_D, axis=1, keepdims=True)
    P_conditional = exp_D / (row_sums + 1e-12)
    
    # Symmetrize to get Joint Probabilities
    n = X.shape[0]
    P = (P_conditional + P_conditional.T) / (2 * n)
    return np.maximum(P, 1e-12)

print("Calculating High-Dimensional structures...")
P = compute_high_dim_probabilities(X, sigma=1.2)

# =====================================================================
# STEP 2: Initialize Low-Dimensional Embedding
# =====================================================================
# Typically initialized with small random Gaussian values
Y = np.random.normal(0, 1e-4, (X.shape[0], 2))

# =====================================================================
# STEP 3 & 4: Compute Q and Optimize via KL Divergence Gradient Descent
# =====================================================================
def compute_low_dim_probabilities(Y):
    """Computes the low-dimensional joint probability matrix Q using Student-t."""
    D_Y = compute_pairwise_distances(Y)
    
    # Student-t distribution kernel: inverse of (1 + dist^2)
    inv_dist = 1.0 / (1.0 + D_Y)
    np.fill_diagonal(inv_dist, 0)  # Condition: q_ii = 0
    
    Q = inv_dist / np.sum(inv_dist)
    return np.maximum(Q, 1e-12), inv_dist

def compute_gradient(P, Q, Y, inv_dist):
    """Computes the gradient of the KL Divergence with respect to Y."""
    n = Y.shape[0]
    grad = np.zeros_like(Y)
    PQ_diff = P - Q
    
    for i in range(n):
        # Direction vector from point i to all other points
        direction = Y[i, :] - Y
        # Scale direction vector by the distribution densities
        scaled_weight = (PQ_diff[i, :] * inv_dist[i, :])[:, np.newaxis]
        grad[i, :] = 4 * np.sum(scaled_weight * direction, axis=0)
        
    return grad

# Optimization Hyperparameters
learning_rate = 50.0
iterations = 500

print(f"Starting Gradient Descent optimization for {iterations} epochs...")
for epoch in range(iterations):
    # Compute low-dimensional probabilities
    Q, inv_dist = compute_low_dim_probabilities(Y)
    
    # Evaluate current cost (KL Divergence)
    if epoch % 100 == 0 or epoch == iterations - 1:
        kl_divergence = np.sum(P * np.log(P / Q))
        print(f"  Epoch {epoch:03d} -> KL Divergence Loss: {kl_divergence:.4f}")
        
    # Calculate gradients and step downstream
    grad = compute_gradient(P, Q, Y, inv_dist)
    Y -= learning_rate * grad

# =====================================================================
# STEP 5: Visualize the Results
# =====================================================================
plt.figure(figsize=(10, 5))

# Plot High-Dimensional original clusters using a 2D slice projection
plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='plasma', edgecolors='k', alpha=0.8)
plt.title("Original High-Dim Space (Raw 2D Slice)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True, alpha=0.3)

# Plot Optimized t-SNE Embedding
plt.subplot(1, 2, 2)
plt.scatter(Y[:, 0], Y[:, 1], c=y, cmap='plasma', edgecolors='k', alpha=0.8)
plt.title("t-SNE Embedded Space (From Scratch)")
plt.xlabel("Dimension 1")
plt.ylabel("Dimension 2")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
