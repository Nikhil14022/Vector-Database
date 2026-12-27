from typing import Any, Dict, List, Tuple
import numpy as np
from .base import BaseIndex
from .flat import FlatIndex
from .hnsw import HNSWIndex

class AdaptiveIndex(BaseIndex):
    """
    Adaptive Index that switches strategy based on dataset size.
    < THRESHOLD: FlatIndex (Brute Force)
    >= THRESHOLD: HNSWIndex (Graph)
    """
    THRESHOLD = 100 # Low for demo purposes, typically 10,000
    
    def __init__(self, dimension: int, metric: str = "l2", storage: Any = None, **kwargs):
        super().__init__(dimension, metric)
        self.storage = storage # Need storage ref for HNSW promotion
        self.kwargs = kwargs
        
        # Start with Flat
        self.current_index = FlatIndex(dimension, metric=metric)
        self.is_hnsw = False
        
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        # Add to current
        self.current_index.add(vectors, ids)
        
        # Check promotion
        if not self.is_hnsw and self._count() >= self.THRESHOLD:
            self._promote_to_hnsw()
            
    def search(self, query: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        return self.current_index.search(query, k)
        
    def _count(self) -> int:
        if self.storage:
            return self.storage.size
        # Fallback if standalone (unlikely for Adaptive)
        return len(self.current_index.vectors) if hasattr(self.current_index, 'vectors') else 0

    def _promote_to_hnsw(self):
        print(f"AdaptiveIndex: Promoting to HNSW (Size >= {self.THRESHOLD})...")
        hnsw = HNSWIndex(self.dimension, metric=self.metric, storage=self.storage, **self.kwargs)
        
        # We need to populate HNSW.
        # If we have storage, use it.
        # If FlatIndex has vectors, use them (but FlatIndex stores vectors in memory)
        
        if self.storage:
            vecs, ids = self.storage.get_all()
            hnsw.add(vecs, ids)
        else:
            # Fallback: Scrape from Flat
            # FlatIndex stores vectors in self.vectors
            hnsw.add(np.array(self.current_index.vectors), np.array(self.current_index.ids))
            
        self.current_index = hnsw
        self.is_hnsw = True
        
    def save(self, path: str) -> None:
        # Save wrapper metadata + current index
        # For simplicity, we just delegate to current index save, 
        # but we need to know what to load back.
        # Maybe save a wrapper struct?
        # Or simple hack: Save current index. Load assumes user knows or we detect?
        # Better: Save as directory with metadata.json
        import os
        import pickle
        
        if not os.path.exists(path):
            os.makedirs(path)
            
        meta = {
            "is_hnsw": self.is_hnsw,
            "dimension": self.dimension,
            "metric": self.metric,
            "kwargs": self.kwargs
        }
        with open(os.path.join(path, "adaptive_meta.pkl"), "wb") as f:
            pickle.dump(meta, f)
            
        self.current_index.save(os.path.join(path, "index.data"))
        
    def load(self, path: str) -> None:
        import os
        import pickle
        
        if os.path.isdir(path):
             with open(os.path.join(path, "adaptive_meta.pkl"), "rb") as f:
                 meta = pickle.load(f)
             self.dimension = meta["dimension"]
             self.metric = meta["metric"]
             self.kwargs = meta["kwargs"]
             self.is_hnsw = meta["is_hnsw"]
             
             inner_path = os.path.join(path, "index.data")
             if self.is_hnsw:
                 self.current_index = HNSWIndex(self.dimension, metric=self.metric, storage=self.storage, **self.kwargs)
             else:
                 self.current_index = FlatIndex(self.dimension, metric=self.metric)
                 
             self.current_index.load(inner_path)
        else:
            # Fallback or error
            pass
