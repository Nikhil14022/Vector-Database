import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple
import os

from .indexes.flat import FlatIndex
from .indexes.ivf import IVFIndex
from .indexes.pq_index import PQIndex
from .indexes.hnsw import HNSWIndex
from .storage import VectorStorage, MetadataStore
from .filters import Filter
from .persistence import PersistenceManager
from .utils import normalize_vector
from .embeddings import BaseEmbedder

class VectorDB:
    """
    Main Interface for the Deep Vector Database.
    Orchestrates Indexing, Storage, and Retrieval.
    Supports Partitioning (Sharding) and Auto-Embedding.
    """
    
    def __init__(self, dimension: int, index_type: str = "flat", metric: str = "l2", embedder: Optional[BaseEmbedder] = None, **kwargs):
        """
        Args:
            dimension: Dimensionality of vectors.
            index_type: 'flat', 'ivf', 'pq', 'hnsw'.
            metric: 'l2', 'cosine', 'dot'.
            embedder: Optional component to convert text -> vector automatically.
            kwargs: Additional parameters for indices (e.g., n_clusters, M).
        """
        self.dimension = dimension
        self.index_type = index_type.lower()
        self.metric = metric
        self.index_params = kwargs
        self.embedder = embedder
        
        # Components
        self.storage = VectorStorage(dimension)
        self.metadata = MetadataStore()
        
        # Partitioning: Name -> Index
        self.indexes: Dict[str, Any] = {}
        
        # Create default partition
        self._create_index("default")
        
    def _create_index(self, partition: str):
        if partition in self.indexes:
            return
            
        if self.index_type == "flat":
            index = FlatIndex(self.dimension, metric=self.metric)
        elif self.index_type == "ivf":
            n_clusters = self.index_params.get("n_clusters", 100)
            n_probe = self.index_params.get("n_probe", 5)
            index = IVFIndex(self.dimension, n_clusters=n_clusters, n_probe=n_probe, metric=self.metric)
        elif self.index_type == "pq":
            m = self.index_params.get("m", 8)
            n_bits = self.index_params.get("n_bits", 8)
            index = PQIndex(self.dimension, m=m, n_bits=n_bits, metric=self.metric)
        elif self.index_type == "hnsw":
            M = self.index_params.get("M", 16)
            ef_construction = self.index_params.get("ef_construction", 100)
            ef_search = self.index_params.get("ef_search", 50)
            # Pass storage to HNSW for optimization
            # Note: HNSW optimization currently assumes global storage.
            # If we partition, multiple HNSWs share same storage.
            # This is fine as long as HNSW manages its own graph nodes (IDs).
            index = HNSWIndex(self.dimension, M=M, ef_construction=ef_construction, ef_search=ef_search, metric=self.metric, storage=self.storage)
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")
            
        self.indexes[partition] = index

    def add(self, 
            ids: Union[List[Any], np.ndarray], 
            vectors: Union[List[float], np.ndarray], 
            metadata: Optional[List[Dict]] = None,
            partition: str = "default") -> None:
        """
        Adds vectors to the database partition.
        """
        vectors = np.asarray(vectors, dtype=np.float32)
        ids = np.asarray(ids)
        
        if len(vectors) != len(ids):
            raise ValueError("Size mismatch between vectors and IDs")
            
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"Vector dimension gap: {vectors.shape[1]} vs {self.dimension}")
            
        # Ensure partition exists
        self._create_index(partition)
        index = self.indexes[partition]
            
        # 1. Update Storage (Global)
        self.storage.add(vectors, ids)
        
        # 2. Update Metadata (Global)
        if metadata:
            if len(metadata) != len(vectors):
                raise ValueError("Metadata length mismatch")
            self.metadata.add(ids, metadata)
            
        # 3. Update Index (Partition specific)
        if isinstance(index, (IVFIndex, PQIndex)) and not index.is_trained:
             min_needed = index.n_clusters if isinstance(index, IVFIndex) else 256
             if len(vectors) >= min_needed:
                 print(f"Auto-training {partition} ({self.index_type}) on initial batch...")
                 index.train(vectors)
                 index.add(vectors, ids)
             else:
                 raise RuntimeError(f"Index {partition} needs training. Add > {min_needed} vectors.")
        else:
            index.add(vectors, ids)
            
    def add_texts(self, 
                  texts: List[str], 
                  ids: List[Any], 
                  metadata: Optional[List[Dict]] = None, 
                  partition: str = "default") -> None:
        """
        Converts text to vectors and adds them.
        Requires embedder to be set during init.
        """
        if not self.embedder:
            raise ValueError("No embedder configured. Pass 'embedder' to VectorDB init.")
            
        vectors = self.embedder.embed_batch(texts)
        self.add(ids, vectors, metadata, partition)

    def search(self, 
               query: Union[List[float], np.ndarray, str], 
               k: int = 10, 
               filters: Optional[Dict] = None,
               partition: str = "default") -> List[Dict[str, Any]]:
        """
        Searches in the specified partition.
        Query can be vector or text (if embedder present).
        """
        # 1. Handle Query Type
        if isinstance(query, str):
            if not self.embedder:
                raise ValueError("String query provided but no embedder configured.")
            query_vec = self.embedder.embed_text(query)
        else:
            query_vec = np.asarray(query, dtype=np.float32)
            
        if query_vec.shape[-1] != self.dimension:
             raise ValueError(f"Query dim mismatch: {query_vec.shape[-1]} vs {self.dimension}")
             
        # 2. Use Index
        if partition not in self.indexes:
            return []
            
        index = self.indexes[partition]
        
        # 3. Apply Filters?
        # Filter logic usually reduces search space.
        # If we have MetadataIndex, we get candidate IDs first.
        candidates = None
        if filters:
            candidates = self.metadata.query(filters)
            if not candidates:
                return [] # No match for filters
                
        # 4. Search
        # Does Index support filtering?
        # Our basic indices (Flat, HNSW) don't natively take 'candidates' yet except via post-filtering or masks.
        # Impl: Post-filtering (search k*N, filter, crop).
        # Optimization: Pass candidates if index supports 'search_with_filter' (Future).
        # For now: search k, check filter. If not enough, search more?
        # Simple strategy: Search k*5, filter by candidates.
        
        search_k = k
        if filters: search_k = k * 5
        
        dists, r_ids = index.search(query_vec, k=search_k)
        
        # Result formatting
        results = []
        # Support batch output or single
        if len(dists) == 0: return []
        
        # Assuming single query vector for now
        # If index.search returns batch (1, k), take [0]
        if hasattr(dists, 'ndim') and dists.ndim == 2:
            d_list = dists[0]
            i_list = r_ids[0]
        else:
            d_list = dists
            i_list = r_ids
            
        count = 0
        for d, doc_id in zip(d_list, i_list):
            # Check filter
            if filters and (doc_id not in candidates):
                continue
                
            # Fetch Metadata
            meta = self.metadata.get(doc_id)
            
            results.append({
                "id": doc_id,
                "score": 1.0 / (1.0 + d) if self.metric == 'l2' else float(d),
                "distance": float(d),
                "metadata": meta
            })
            count += 1
            if count >= k:
                break
                
        return results

    def save(self, path: str) -> None:
        PersistenceManager.save(path, self)
        
    @classmethod
    def load(cls, path: str) -> 'VectorDB':
        return PersistenceManager.load(path, cls)
        
    def rebuild_index(self) -> None:
        """Rebuilds all indexes."""
        pass # Todo: iterate partitions

    def count(self) -> int:
        return self.storage.size
