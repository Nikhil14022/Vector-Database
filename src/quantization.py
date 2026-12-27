import numpy as np
from typing import Tuple, List, Optional
from .clustering import KMeans
from .metrics import euclidean_distance

class ProductQuantizer:
    """
    Product Quantizer (PQ) for vector compression and fast approximate search.
    Splits vectors into M sub-vectors and quantizes each subspace independently.
    
    Attributes:
        m (int): Number of sub-vectors (must divide dimension).
        n_bits (int): Number of bits per sub-vector (default 8 -> 256 centroids).
    """
    
    def __init__(self, m: int, n_bits: int = 8, seed: int = 42):
        self.m = m
        self.n_bits = n_bits
        self.k_sub = 2 ** n_bits # usually 256
        self.seed = seed
        self.d_sub: Optional[int] = None
        
        # Centroids: (M, K_sub, D_sub)
        self.centroids: Optional[np.ndarray] = None
        self.is_trained = False
        
    def train(self, data: np.ndarray) -> None:
        """
        Trains M K-Means clusterers, one for each subspace.
        """
        N, D = data.shape
        if D % self.m != 0:
            raise ValueError(f"Dimension {D} not divisible by M={self.m}")
            
        self.d_sub = D // self.m
        
        # Prepare centroids storage
        self.centroids = np.zeros((self.m, self.k_sub, self.d_sub), dtype=np.float32)
        
        # Train each subspace
        print(f"Training PQ with M={self.m}, D_sub={self.d_sub}...")
        
        for i in range(self.m):
            # Extract sub-vectors: (N, D_sub)
            start = i * self.d_sub
            end = (i + 1) * self.d_sub
            sub_data = data[:, start:end]
            
            # Train KMeans
            # Requires enough data: N > 256
            kmeans = KMeans(k=self.k_sub, max_iters=20, seed=self.seed + i)
            # If not enough data, this will fail or duplicate centroids.
            # Assuming sufficient data provided (usually calibrated on thousands).
            kmeans.fit(sub_data)
            self.centroids[i] = kmeans.centroids
            
        self.is_trained = True
        
    def encode(self, data: np.ndarray) -> np.ndarray:
        """
        Encodes vectors into PQ codes.
        
        Returns:
            codes: (N, M) array of uint8 (or uint16 if n_bits > 8).
        """
        if not self.is_trained:
            raise RuntimeError("PQ not trained.")
            
        N = len(data)
        codes = np.zeros((N, self.m), dtype=np.uint8) # Assuming 8-bit
        
        for i in range(self.m):
            start = i * self.d_sub
            end = (i + 1) * self.d_sub
            sub_data = data[:, start:end]
            
            # Assign to nearest centroid in subspace
            # We can reuse KMeans.predict logic or custom distance calc
            # sub_data: (N, D_sub), centroids[i]: (K, D_sub)
            
            # Simple broadcast L2 assignment
            # (N, 1, D) - (1, K, D)
            # Opt for large N: use loop or batching?
            # For 256 centroids, it's small.
            
            # Vectorized assignment
            # dists: (N, K)
            # Expansion:
            X = sub_data
            C = self.centroids[i]
            
            # ||x - c||^2 = x^2 + c^2 - 2xc
            x_sq = np.sum(X**2, axis=1, keepdims=True)
            c_sq = np.sum(C**2, axis=1)
            dot = np.dot(X, C.T)
            
            dists = x_sq + c_sq - 2 * dot
            labels = np.argmin(dists, axis=1)
            codes[:, i] = labels.astype(np.uint8)
            
        return codes

    def compute_distance_table(self, query: np.ndarray) -> np.ndarray:
        """
        Precomputes distances between query sub-vectors and all centroids.
        Used for Asymmetric Distance Computation (ADC).
        
        Args:
            query: (D,) single query vector.
            
        Returns:
            table: (M, K_sub) distance table.
        """
        table = np.zeros((self.m, self.k_sub), dtype=np.float32)
        
        for i in range(self.m):
            start = i * self.d_sub
            end = (i + 1) * self.d_sub
            q_sub = query[start:end] # (D_sub,)
            
            # Compute dist to all C[i] -> (K_sub, D_sub)
            # Result -> (K_sub,)
            # Using L2 squared usually for speed, then sqrt at end? 
            # Standard PQ uses squared L2.
            
            diff = self.centroids[i] - q_sub
            dists_sq = np.sum(diff**2, axis=1)
            table[i] = dists_sq
            
        return table
