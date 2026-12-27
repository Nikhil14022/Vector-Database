from typing import List, Dict, Any, Union
import numpy as np

class Reranker:
    """
    Two-stage retrieval reranker.
    Stage 1: Fast ANN or Hybrid (already done).
    Stage 2: Re-scoring top-N candidates with exact distance or another model.
    """
    
    @staticmethod
    def rerank(query_vector: np.ndarray, 
               candidates: List[Dict[str, Any]], 
               vectors_map: Dict[Any, np.ndarray], 
               metric_fn: Any,
               top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Re-scores candidates using exact vector distance.
        External vectors_map needed (ID -> Vector). 
        In our DB, this corresponds to fetching vectors from Storage.
        """
        # If candidates are few, this is fast.
        
        rescored = []
        for cand in candidates:
            # Skip if no vector (e.g. text-only match without vector?)
            # Assuming all have valid IDs in storage
            cid = cand['id']
            if cid not in vectors_map:
                # Should not happen in consistent DB
                continue
                
            vec = vectors_map[cid]
            dist = metric_fn(query_vector, vec)
            
            # Update score
            cand['original_score'] = cand['score']
            cand['score'] = float(dist) # Note: metric could be dist (lower is better) or sim (higher is better)
            # We assume metric_fn returns distance for now.
            rescored.append(cand)
            
        # Sort
        # If it's distance, Sort ASC. If similarity, Sort DESC.
        # engine.py defaults: usually dist (L2). 
        # But HNSW returns distances.
        # Let's assume Distance (L2) -> asc
        rescored.sort(key=lambda x: x['score']) 
        
        return rescored[:top_k]
