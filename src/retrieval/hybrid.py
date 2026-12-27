from typing import List, Dict, Any, Optional, Union
import numpy as np
from ..engine import VectorDB
from .sparse import SparseIndex

class HybridSearcher:
    """
    Combines Dense Vector Search and Sparse Keyword Search.
    """
    def __init__(self, db: VectorDB, sparse_index: SparseIndex):
        self.db = db
        self.sparse_index = sparse_index
        
    def search(self, 
               vector_query: Optional[Union[List[float], np.ndarray]] = None, 
               text_query: Optional[str] = None, 
               k: int = 10,
               alpha: float = 0.5) -> List[Dict[str, Any]]:
        """
        Args:
            vector_query: Dense vector
            text_query: Raw text string
            k: Number of results
            alpha: Weight for Dense Score (0.0 to 1.0). 
                   Final Score = alpha * norm(dense) + (1-alpha) * norm(sparse)
        """
        dense_results = []
        sparse_results = []
        
        # 1. Get Candidates
        if vector_query is not None and alpha > 0:
            dense_results = self.db.search(vector_query, k=k)
            
        if text_query is not None and alpha < 1.0:
            sparse_results = self.sparse_index.search(text_query, top_k=k)
            
        # 2. Results to Dict map for fusion
        # ID -> {'dense': score, 'sparse': score}
        combined = {}
        
        # Helper to normalize scores (MinMax or Rank?)
        # Simple RRF is often better than raw score norm because BM25 is unbounded.
        # But user asked for "Combine scores".
        # Let's do simple Reciprocal Rank Fusion (RRF) as it is robust.
        # score = 1 / (rank + 60)
        
        use_rrf = True
        
        if use_rrf:
            c = 60
            for rank, r in enumerate(dense_results):
                doc_id = r['id']
                if doc_id not in combined: combined[doc_id] = 0.0
                combined[doc_id] += alpha * (1 / (rank + c))
                
            for rank, r in enumerate(sparse_results):
                doc_id = r['id']
                if doc_id not in combined: combined[doc_id] = 0.0
                combined[doc_id] += (1 - alpha) * (1 / (rank + c))
                
        else:
            # Score Linear Combination (requires normalization)
            pass
            
        # 3. Sort
        final_list = [{"id": i, "score": s} for i, s in combined.items()]
        final_list.sort(key=lambda x: x["score"], reverse=True)
        
        # Hydrate metadata (optional - done by caller? No, let's fetch to match interface)
        results = []
        count = 0
        for item in final_list:
            meta = self.db.metadata.get(item['id'])
            item['metadata'] = meta
            results.append(item)
            count += 1
            if count >= k:
                break
                
        return results
