from abc import ABC, abstractmethod
import numpy as np
from typing import List, Tuple, Any, Optional

class BaseIndex(ABC):
    """
    Abstract Base Class for all Vector Indices.
    Enforces a standard API for training, adding, and searching vectors.
    """
    
    def __init__(self, dimension: int, metric: str = "l2"):
        """
        Args:
            dimension: Dimensionality of vectors.
            metric: Distance metric name (e.g., 'l2', 'cosine').
        """
        self.dimension = dimension
        self.metric = metric
        self.is_trained = False

    @abstractmethod
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        """
        Adds vectors to the index.
        
        Args:
            vectors: (N, D) float array of vectors.
            ids: (N,) or (N, 1) integer/string array of identifiers.
        """
        pass
    
    @abstractmethod
    def search(self, query: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Searches for the k nearest neighbors.
        
        Args:
            query: (D,) or (N, D) query vector(s).
            k: Number of neighbors to return.
            
        Returns:
            distances: (N, k) array of distances
            ids: (N, k) array of IDs
        """
        pass
        
    def train(self, vectors: np.ndarray) -> None:
        """
        Trains the index (optional for FlatIndex, required for IVF).
        
        Args:
            vectors: Training data (N, D).
        """
        self.is_trained = True

    def validate_input(self, vectors: np.ndarray) -> None:
        """Helper to ensure input dimensions match the index."""
        if vectors.shape[-1] != self.dimension:
            raise ValueError(f"Input dimension {vectors.shape[-1]} != Index dimension {self.dimension}")

    def save(self, path: str) -> None:
        """Save index state to disk."""
        raise NotImplementedError

    def load(self, path: str) -> None:
        """Load index state from disk."""
        raise NotImplementedError
