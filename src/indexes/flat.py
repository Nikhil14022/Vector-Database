import numpy as np
from typing import Tuple, Optional
import pickle
import os

from .base import BaseIndex
from ..metrics import get_metric

class FlatIndex(BaseIndex):
    """
    Exact Search Index (Brute Force).
    Stores all vectors in memory and computes distance to all of them during search.
    """
    
    def __init__(self, dimension: int, metric: str = "l2"):
        super().__init__(dimension, metric)
        self.metric_fn = get_metric(metric)
        self.vectors: Optional[np.ndarray] = None
        self.ids: Optional[np.ndarray] = None
        self.is_trained = True 

    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        ids = np.asarray(ids)
        self.validate_input(vectors)
        
        if len(vectors) != len(ids):
            raise ValueError("Vectors and IDs must have the same length")

        if self.vectors is None:
            self.vectors = vectors
            self.ids = ids
        else:
            self.vectors = np.concatenate([self.vectors, vectors], axis=0)
            self.ids = np.concatenate([self.ids, ids], axis=0)

    def search(self, query: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        if self.vectors is None or len(self.vectors) == 0:
            return np.array([]), np.array([])
            
        query = np.asarray(query, dtype=np.float32)
        
        # Ensure query is (N, D)
        single_query = False
        if query.ndim == 1:
            query = query[None, :]
            single_query = True
            
        self.validate_input(query)
        
        # Calculate Distances
        # We need a Distance Matrix (N_query, N_db)
        # Cosine/IP handle (N, D) vs (M, D) -> (N, M) via np.inner internally
        # L2/L1 need broadcasting preparation: (N, 1, D) vs (M, D) -> (N, M, D) -> norm
        
        if self.metric in ["euclidean", "l2", "manhattan", "l1"]:
            # Reshape query for broadcasting
            # query: (N, 1, D)
            # vectors: (M, D) (automatically becomes (1, M, D) in broadcast)
            dists = self.metric_fn(query[:, np.newaxis, :], self.vectors)
        else:
            # Cosine / IP
            dists = self.metric_fn(query, self.vectors)
        
        # Find Top-K
        k = min(k, len(self.vectors))
        
        if self.metric in ["cosine", "inner_product", "dot"]:
            # Largest first
            # Safe partition index check
            part_idx = min(k, len(self.vectors) - 1)
            indices = np.argpartition(-dists, part_idx, axis=1)[:, :k]
        else:
            # Smallest first
            part_idx = min(k, len(self.vectors) - 1)
            indices = np.argpartition(dists, part_idx, axis=1)[:, :k]
            
        # Refine order
        row_indices = np.arange(len(query))[:, None]
        top_dists = dists[row_indices, indices]
        
        if self.metric in ["cosine", "inner_product", "dot"]:
            sort_order = np.argsort(-top_dists, axis=1)
        else:
            sort_order = np.argsort(top_dists, axis=1)
            
        final_indices = indices[row_indices, sort_order]
        final_dists = top_dists[row_indices, sort_order]
        
        final_ids = self.ids[final_indices]
        
        if single_query:
            return final_dists[0], final_ids[0]
            
        return final_dists, final_ids

    def save(self, path: str) -> None:
        data = {
            "dimension": self.dimension,
            "metric": self.metric,
            "vectors": self.vectors,
            "ids": self.ids
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
            
    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        
        self.dimension = data["dimension"]
        self.metric = data["metric"]
        self.vectors = data["vectors"]
        self.ids = data["ids"]
        self.metric_fn = get_metric(self.metric)
        self.is_trained = True
