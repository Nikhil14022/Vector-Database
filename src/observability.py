import time
import functools
import numpy as np
from typing import Callable, List, Dict, Any, Tuple
import statistics

class LatencyMonitor:
    """
    Tracks function latency stats.
    """
    def __init__(self):
        self.latencies: List[float] = []
        
    def measure(self, func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            res = func(*args, **kwargs)
            end = time.perf_counter()
            self.latencies.append(end - start)
            return res
        return wrapper
        
    def get_stats(self) -> Dict[str, float]:
        if not self.latencies:
            return {}
        return {
            "p50": statistics.median(self.latencies),
            "p95": statistics.quantiles(self.latencies, n=20)[18] if len(self.latencies) >= 20 else max(self.latencies),
            "avg": statistics.mean(self.latencies),
            "max": max(self.latencies)
        }

class RecallEvaluator:
    """
    Evaluates ANN Index Recall vs Brute Force.
    """
    @staticmethod
    def compute_recall(index: Any, 
                      storage_vectors: np.ndarray, 
                      storage_ids: np.ndarray,
                      queries: np.ndarray, 
                      k: int = 10) -> float:
        """
        Computes average Recall@K.
        """
        queries = np.asarray(queries, dtype=np.float32)
        n_queries = len(queries)
        total_recall = 0.0
        
        # Brute Force Ground Truth
        # For small scale: CDist
        # For large scale: Batch
        
        # Using simplistic loop for clarity/demo
        for i in range(n_queries):
            q = queries[i]
            
            # Exact Top-K
            dists = np.linalg.norm(storage_vectors - q, axis=1) # L2
            # Sort
            top_indices = np.argsort(dists)[:k]
            gt_ids = set(storage_ids[top_indices])
            
            # ANN Top-K
            # index.search returns (dists, ids)
            # Assuming index.search supports single vector or we batch?
            # Index.search usually takes batch.
            # But let's call per query to match logic or batch call if index supports it.
            # HNSW supports batch.
            
            # We call search for this query
            # Output format: batch_dists, batch_ids
            # q shape (D,) -> search expects (1, D) if batch, or (D,)
            
            ann_dists, ann_ids = index.search(q, k=k)
            # ann_ids might be array of arrays if batch, or array if single?
            # Our HNSW returns: if single_query -> batch_dists[0], batch_ids[0]
            # So ann_ids is 1D array of IDs.
            
            retrieved_ids = set(ann_ids)
            
            # Intersection
            hits = len(gt_ids.intersection(retrieved_ids))
            total_recall += hits / k
            
        return total_recall / n_queries
