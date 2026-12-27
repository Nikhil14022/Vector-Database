import numpy as np
from typing import Optional, Tuple
from .metrics import euclidean_distance

class KMeans:
    """
    Custom Implementation of K-Means Clustering (Lloyd's Algorithm).
    Designed to be deterministic and memory-aware.
    """
    
    def __init__(self, k: int, max_iters: int = 100, tolerance: float = 1e-4, seed: int = 42):
        """
        Args:
            k: Number of clusters.
            max_iters: Maximum iterations.
            tolerance: Convergence threshold for centroid movement.
            seed: Random seed for initialization.
        """
        self.k = k
        self.max_iters = max_iters
        self.tolerance = tolerance
        self.seed = seed
        self.centroids: Optional[np.ndarray] = None
        
    def fit(self, X: np.ndarray) -> None:
        """
        fits the K-Means model to the data X.
        
        Args:
            X: Input data (N, D).
        """
        # Reproducibility
        rng = np.random.default_rng(self.seed)
        
        N, D = X.shape
        if N < self.k:
            raise ValueError(f"Not enough data points ({N}) for {self.k} clusters.")
            
        # 1. Initialization: Randomly choose K points as initial centroids
        indices = rng.choice(N, self.k, replace=False)
        self.centroids = X[indices].copy()
        
        for i in range(self.max_iters):
            # 2. Assignment Step
            # Compute distance from each point to each centroid
            # X: (N, D), Centroids: (K, D)
            # Distance Matrix: (N, K)
            
            # Use broadcasting or a loop depending on memory constraints.
            # For robustness with large N, we might want to batch this.
            # Here we assume vectors fit in memory (as per requirement).
            # broadcasting: (N, 1, D) - (1, K, D) -> (N, K, D) -> Norm -> (N, K)
            # This can be heavy on memory.
            
            # Optimization: ||a - b||^2 = ||a||^2 + ||b||^2 - 2<a, b>
            # This is much more memory efficient than (N, K, D) expansion.
            
            # Squared norms of X: (N, 1)
            X_sq_norm = np.sum(X**2, axis=1)[:, np.newaxis]
            # Squared norms of Centroids: (1, K)
            C_sq_norm = np.sum(self.centroids**2, axis=1)[np.newaxis, :]
            # Dot product: (N, K)
            dot_prod = np.dot(X, self.centroids.T)
            
            dists_sq = X_sq_norm + C_sq_norm - 2 * dot_prod
            
            # Labels: (N,) - Index of the closest centroid
            labels = np.argmin(dists_sq, axis=1)
            
            # 3. Update Step
            new_centroids = np.zeros_like(self.centroids)
            counts = np.zeros(self.k)
            
            # Aggregate points for each cluster
            # Can be done with np.add.at but manual loop over K is clear and fine for reasonable K (e.g. < 10000)
            for k_idx in range(self.k):
                mask = (labels == k_idx)
                if np.any(mask):
                    cluster_points = X[mask]
                    new_centroids[k_idx] = np.mean(cluster_points, axis=0)
                    counts[k_idx] = len(cluster_points)
                else:
                    # Handle empty cluster: Re-initialize randomly from data
                    # (Simple strategy: keep old centroid or pick random point)
                    # We pick a random point to restart this dead cluster
                    rand_idx = rng.choice(N)
                    new_centroids[k_idx] = X[rand_idx]
            
            # check convergence
            shift = np.linalg.norm(self.centroids - new_centroids)
            self.centroids = new_centroids
            
            if shift < self.tolerance:
                # print(f"Converged at iteration {i} with shift {shift}")
                break
                
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Assigns new points to the nearest cluster.
        Returns:
            labels: (N,) array of cluster indices.
        """
        if self.centroids is None:
            raise RuntimeError("Model is not fitted.")
            
        # Same distance optimization as in fit
        X_sq_norm = np.sum(X**2, axis=1)[:, np.newaxis]
        C_sq_norm = np.sum(self.centroids**2, axis=1)[np.newaxis, :]
        dot_prod = np.dot(X, self.centroids.T)
        dists_sq = X_sq_norm + C_sq_norm - 2 * dot_prod
        
        return np.argmin(dists_sq, axis=1)
