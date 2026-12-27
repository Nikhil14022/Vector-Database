import numpy as np
from typing import Tuple, List, Dict, Any
import pickle
from .base import BaseIndex
from ..metrics import get_metric
from ..clustering import KMeans

class IVFIndex(BaseIndex):
    """
    Inverted File Index (IVF).
    - Clusters the vector space using K-Means.
    - Stores vectors in lists associated with each cluster (centroid).
    - At search time, checks only the closest `nprobe` clusters.
    """
    
    def __init__(self, dimension: int, n_clusters: int = 100, n_probe: int = 5, metric: str = "l2"):
        super().__init__(dimension, metric)
        self.n_clusters = n_clusters
        self.n_probe = n_probe
        self.kmeans = KMeans(k=n_clusters, seed=42)
        self.metric_fn = get_metric(metric)
        
        # Inverted Lists: Map cluster_id -> (vectors, ids)
        # We store them as standard python lists initially for easy appending, 
        # then could optimize to arrays if needed.
        # structure: { cluster_id: {'vectors': [v1, ...], 'ids': [id1, ...]} }
        self.inverted_lists: Dict[int, Dict[str, List]] = {
            i: {'vectors': [], 'ids': []} for i in range(n_clusters)
        }
        
    def train(self, vectors: np.ndarray) -> None:
        """
        Trains the quantizer (KMeans) on the provided vectors.
        """
        self.validate_input(vectors)
        if len(vectors) < self.n_clusters:
             raise ValueError(f"Need at least {self.n_clusters} vectors to train IVF")
             
        # print("Training IVF Coarse Quantizer...")
        self.kmeans.fit(vectors)
        self.is_trained = True
        
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        if not self.is_trained:
            # Auto-train if not trained? Or raise error? 
            # Standard practice: raise error or train on this batch if it's large enough.
            # We'll raise error to force explicit workflow.
            raise RuntimeError("Index must be trained before adding data.")
            
        vectors = np.asarray(vectors, dtype=np.float32)
        ids = np.asarray(ids)
        self.validate_input(vectors)
        
        # 1. Assign vectors to clusters
        cluster_assignments = self.kmeans.predict(vectors)
        
        # 2. Add to inverted lists
        # This loop is in Python, which is slower. 
        # For bulk add, we can optimize by grouping by assignment.
        unique_clusters = np.unique(cluster_assignments)
        
        for cluster_id in unique_clusters:
            mask = (cluster_assignments == cluster_id)
            subset_vectors = vectors[mask]
            subset_ids = ids[mask]
            
            # Extend lists
            # We convert numpy rows back to list of arrays or keep as list of lists
            # For simplicity and appending, list of arrays is fine.
            self.inverted_lists[int(cluster_id)]['vectors'].extend(list(subset_vectors))
            self.inverted_lists[int(cluster_id)]['ids'].extend(list(subset_ids))


    def search(self, query: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_trained:
             return np.array([]), np.array([])
             
        query = np.asarray(query, dtype=np.float32)
        single_query = False
        if query.ndim == 1:
            query = query[None, :]
            single_query = True
        
        batch_dists = []
        batch_ids = []
        
        # Naive implementation: Iterate over each query in the batch
        # Optimizing this requires bulk-searching centroids -> finding unique clusters -> batch searching
        
        # 1. Find nearest centroids for ALL queries
        # Dimensions: query (Q, D), centroids (K, D)
        # We need distances: (Q, K)
        
        # Reuse the distance logic manually since our metric_fn is generic
        # or use KMeans predict logic extended for top-N
        
        # We calculate distance to ALL centroids to find top n_probe
        # metric_fn usually does (N, D) vs (M, D) -> (N, M) distance matrix if implemented optimally
        # Our metric_fn currently relies on broadcasting or loop. 
        # The flat index search logic handles this, maybe we reuse it?
        
        # Let's do simple distance calculation to centroids
        centroid_dists = np.zeros((len(query), self.n_clusters))
        for i in range(len(query)):
             # Expand query to (K, D)
             q_broadcast = np.tile(query[i], (self.n_clusters, 1))
             centroid_dists[i] = self.metric_fn(q_broadcast, self.kmeans.centroids)
        
        # Get top n_probe clusters
        # We want SMALLEST distance (assuming L2 for coarse quantization usually)
        # Usually Coarse Quantizer uses L2 even if Metric is Cosine, but let's stick to chosen metric logic.
        
        if self.metric in ["cosine", "inner_product", "dot"]:
             closest_clusters = np.argsort(-centroid_dists, axis=1)[:, :self.n_probe]
        else:
             closest_clusters = np.argsort(centroid_dists, axis=1)[:, :self.n_probe]
        
        # 2. Search within those clusters
        for i, q_vec in enumerate(query):
            target_clusters = closest_clusters[i]
            
            candidate_vectors = []
            candidate_ids = []
            
            for cid in target_clusters:
                c_vectors = self.inverted_lists[cid]['vectors']
                c_ids = self.inverted_lists[cid]['ids']
                
                if len(c_vectors) > 0:
                    candidate_vectors.extend(c_vectors)
                    candidate_ids.extend(c_ids)
            
            if len(candidate_vectors) == 0:
                # No candidates found
                batch_dists.append(np.full(k, float('inf')))
                batch_ids.append(np.full(k, -1))
                continue
                
            candidate_vectors = np.array(candidate_vectors)
            candidate_ids = np.array(candidate_ids)
            
            # Exact search on candidates
            # Calculate distances
            # (N_candidates, )
            dists = self.metric_fn(q_vec, candidate_vectors)
            
            # Top K
            effective_k = min(k, len(candidate_vectors))
            
            if self.metric in ["cosine", "inner_product", "dot"]:
                top_indices = np.argsort(-dists)[:effective_k]
            else:
                top_indices = np.argsort(dists)[:effective_k]
                
            best_dists = dists[top_indices]
            best_ids = candidate_ids[top_indices]
            
            # Pad if less than k
            if len(best_ids) < k:
                pad_len = k - len(best_ids)
                best_dists = np.concatenate([best_dists, np.full(pad_len, float('inf'))])
                best_ids = np.concatenate([best_ids, np.full(pad_len, -1)])
                
            batch_dists.append(best_dists)
            batch_ids.append(best_ids)
            
        batch_dists = np.array(batch_dists)
        batch_ids = np.array(batch_ids)
        
        if single_query:
            return batch_dists[0], batch_ids[0]
        return batch_dists, batch_ids

    def save(self, path: str) -> None:
        data = {
            "dimension": self.dimension,
            "metric": self.metric,
            "n_clusters": self.n_clusters,
            "n_probe": self.n_probe,
            "centroids": self.kmeans.centroids,
            "inverted_lists": self.inverted_lists,
            "is_trained": self.is_trained
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
            
    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        
        self.dimension = data["dimension"]
        self.metric = data["metric"]
        self.n_clusters = data["n_clusters"]
        self.n_probe = data["n_probe"]
        self.is_trained = data["is_trained"]
        self.inverted_lists = data["inverted_lists"]
        
        self.kmeans = KMeans(k=self.n_clusters)
        self.kmeans.centroids = data["centroids"]
