import numpy as np
from typing import Tuple
import pickle

from .base import BaseIndex
from ..quantization import ProductQuantizer

class PQIndex(BaseIndex):
    """
    Product Quantization Index.
    Compresses vectors from floats to bytes (e.g. 64x compression for M=dim/4, 8-bit).
    Search uses Asymmetric Distance Computation (ADC).
    """
    
    def __init__(self, dimension: int, m: int = 8, n_bits: int = 8, metric: str = "l2"):
        super().__init__(dimension, metric)
        if metric != "l2" and metric != "euclidean":
             # PQ typically assumes L2 for the subspace decomposition.
             # Cosine is possible with normalization prep.
             print("Warning: PQ Index assumes L2 metric logic internally.")
             
        self.m = m
        self.n_bits = n_bits
        self.quantizer = ProductQuantizer(m, n_bits)
        
        self.codes: np.ndarray = np.zeros((0, m), dtype=np.uint8)
        self.ids: np.ndarray = np.array([], dtype=object)
        
    def train(self, vectors: np.ndarray) -> None:
        self.validate_input(vectors)
        self.quantizer.train(vectors)
        self.is_trained = True
        
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        if not self.is_trained:
             raise RuntimeError("PQ Index must be trained.")
             
        vectors = np.asarray(vectors, dtype=np.float32)
        ids = np.asarray(ids)
        
        # Encode
        new_codes = self.quantizer.encode(vectors)
        
        # Append
        if len(self.codes) == 0:
            self.codes = new_codes
            self.ids = ids
        else:
            self.codes = np.concatenate([self.codes, new_codes], axis=0)
            self.ids = np.concatenate([self.ids, ids], axis=0)
            
    def search(self, query: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_trained or len(self.codes) == 0:
            return np.array([]), np.array([])
            
        query = np.asarray(query, dtype=np.float32)
        single_query = False
        if query.ndim == 1:
            query = query[None, :]
            single_query = True
            
        batch_dists = []
        batch_ids = []
        
        # Search loop
        for q_vec in query:
            # 1. Precompute Distance Table: (M, 256)
            # This contains d(query_sub_m, centroid_k)
            dist_table = self.quantizer.compute_distance_table(q_vec)
            
            # 2. Look up distances for all encoded vectors
            # codes: (N, M) -> indices into dist_table
            # We want dists: (N,)
            # dist[i] = sum_m(dist_table[m, codes[i, m]])
            
            # Vectorized lookup
            # Advanced Indexing: dist_table[row_indices, col_indices]
            # row_indices: (N, M) where row[i, j] = j
            # col_indices: codes
            
            N = len(self.codes)
            m_indices = np.arange(self.m) # (M,)
            # Broadcast m_indices to (N, M)
            # This effectively "selects" the correct row in table for each column in codes
            
            # dists shape (N, M)
            # We use broadcasting logic: dist_table is (M, 256)
            # codes is (N, M)
            # We want (N, M) result where result[i, j] = dist_table[j, codes[i, j]]
            
            # Can be done by iterating M or careful indexing
            # Iterating M is safest and distinct enough
            dists_matrix = np.zeros((N, self.m), dtype=np.float32)
            for m_idx in range(self.m):
                dists_matrix[:, m_idx] = dist_table[m_idx, self.codes[:, m_idx]]
                
            # Sum over M -> (N,)
            approx_dists_sq = np.sum(dists_matrix, axis=1)
            # approx_dists = np.sqrt(approx_dists_sq) # Optional, strictly monotonic so not needed for sorting
            
            # Top K
            effective_k = min(k, N)
            top_indices = np.argpartition(approx_dists_sq, effective_k - 1 if effective_k < N else effective_k-1)[:effective_k]
            
            # Sort Top K
            top_dists_sq = approx_dists_sq[top_indices]
            sort_order = np.argsort(top_dists_sq)
            
            final_indices = top_indices[sort_order]
            # final_dists = np.sqrt(top_dists_sq[sort_order]) # Return real L2
            final_dists = top_dists_sq[sort_order] # Return Squared L2 for now (consistency check needed)
            
            batch_dists.append(final_dists)
            batch_ids.append(self.ids[final_indices])
            
        batch_dists = np.array(batch_dists)
        batch_ids = np.array(batch_ids)
        
        if single_query:
            return batch_dists[0], batch_ids[0]
        return batch_dists, batch_ids

    def save(self, path: str) -> None:
        data = {
            "dimension": self.dimension,
            "metric": self.metric,
            "m": self.m,
            "n_bits": self.n_bits,
            "centroids": self.quantizer.centroids,
            "codes": self.codes,
            "ids": self.ids,
            "is_trained": self.is_trained
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
            
    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
            
        self.dimension = data["dimension"]
        self.metric = data["metric"]
        self.m = data["m"]
        self.n_bits = data["n_bits"]
        self.codes = data["codes"]
        self.ids = data["ids"]
        self.is_trained = data["is_trained"]
        
        self.quantizer = ProductQuantizer(self.m, self.n_bits)
        self.quantizer.centroids = data["centroids"]
        self.quantizer.is_trained = True
