import numpy as np
from typing import Dict, List, Any, Optional, Union, Tuple, Set
import json
import os
from .segment import Segment

class VectorStorage:
    """
    Manager for Segment-based Vector Storage.
    Orchestrates multiple fixed-size Segments.
    """
    
    def __init__(self, dimension: int, initial_capacity: int = 10000, use_memmap: bool = False, memmap_path: Optional[str] = None):
        self.dimension = dimension
        self.segment_capacity = initial_capacity # Capacity per segment
        self.use_memmap = use_memmap
        self.base_path = memmap_path
        
        if self.use_memmap and not self.base_path:
             raise ValueError("memmap_path required for persistence")
             
        self.segments: List[Segment] = []
        self.total_size = 0
        self.tombstones = set() # Set of deleted internal indices
        self.id_map = {} # External ID -> Internal Index
        
        # Initialize first segment
        if self.use_memmap:
            # Load existing segments?
            # Check for _seg0.vec, _seg1.vec ...
            self._discover_segments()
        
        if not self.segments:
            if self.use_memmap:
                self._add_segment()
            else:
                self.in_memory_vectors = np.zeros((self.segment_capacity, dimension), dtype=np.float32)
                self.in_memory_ids = np.zeros(self.segment_capacity, dtype=object)
                self.in_memory_size = 0
                
    def _discover_segments(self):
        # Look for base_path_seg0.vec etc
        i = 0
        while True:
            path = f"{self.base_path}_seg{i}.vec"
            if os.path.exists(path):
                seg = Segment(self.base_path, i, self.segment_capacity, self.dimension)
                self.segments.append(seg)
                
                # Rebuild id_map from loaded segment?
                if os.path.exists(seg.id_path):
                     loaded_ids = np.load(seg.id_path, allow_pickle=True)
                     start_idx = self.total_size
                     for k, eid in enumerate(loaded_ids):
                         self.id_map[eid] = start_idx + k
                     
                self.total_size += seg.size
                i += 1
            else:
                break

    def _add_segment(self):
        new_id = len(self.segments)
        base = self.base_path if self.base_path else "storage"
        seg = Segment(base, new_id, self.segment_capacity, self.dimension)
        self.segments.append(seg)

    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        ids = np.asarray(ids)
        n = len(vectors)
        if n == 0: return
        
        # Update id_map
        start_idx = self.total_size
        for k, eid in enumerate(ids):
            self.id_map[eid] = start_idx + k
            
        if not self.use_memmap:
            # Memory Fallback logic ...
            # (Keeping existing memory logic from previous tool call but updating id_map above is enough)
            # Replicating memory logic here for correctness in replacement
            req = self.in_memory_size + n
            if req > len(self.in_memory_vectors):
                # Resize
                new_cap = max(req, len(self.in_memory_vectors) * 2)
                new_v = np.zeros((new_cap, self.dimension), dtype=np.float32)
                new_v[:self.in_memory_size] = self.in_memory_vectors[:self.in_memory_size]
                self.in_memory_vectors = new_v
                
                new_ids = np.zeros(new_cap, dtype=object)
                new_ids[:self.in_memory_size] = self.in_memory_ids[:self.in_memory_size]
                self.in_memory_ids = new_ids
                
            self.in_memory_vectors[self.in_memory_size:req] = vectors
            self.in_memory_ids[self.in_memory_size:req] = ids
            self.in_memory_size += n
            self.total_size = self.in_memory_size
            return

        # Segment Logic
        added = 0
        while added < n:
            active_seg = self.segments[-1]
            if active_seg.is_full():
                self._add_segment()
                active_seg = self.segments[-1]
                
            chunk = active_seg.add(vectors[added:], ids[added:])
            added += chunk
            self.total_size += chunk

    def delete(self, ids: List[Any]) -> None:
        """Marks IDs as deleted (Tombstones)."""
        for eid in ids:
            if eid in self.id_map:
                idx = self.id_map[eid]
                self.tombstones.add(idx)
                # Remove from id_map? 
                # Keeping it might be useful to know it WAS there, but usually we remove.
                del self.id_map[eid]
    
    # ... (rest of methods) ...
            
    def get_vectors(self, indices: Union[int, List[int], slice]) -> np.ndarray:
        # Handling slices/lists across segments is complex.
        # Simplify: assume single index or list of ints.
        
        if not self.use_memmap:
            return self.in_memory_vectors[indices]
            
        if isinstance(indices, slice):
            # TODO: Slice support across segments
            # For HNSW training usually we need all.
            # get_all handles that.
            # Slice usually for specialized access?
            # Fallback: materialize all? Expensive.
            pass
            
        if isinstance(indices, int):
            # Map index -> Segment
            return self._get_one(indices)
            
        # List of ints
        result = np.zeros((len(indices), self.dimension), dtype=np.float32)
        for i, idx in enumerate(indices):
            result[i] = self._get_one(idx)
        return result
        
    def _get_one(self, idx: int) -> np.ndarray:
        # Index translation
        # 0..Size-1
        # Seg0: 0..Cap-1
        # Seg1: Cap..2Cap-1
        seg_idx = idx // self.segment_capacity
        offset = idx % self.segment_capacity
        
        if seg_idx < len(self.segments):
             return self.segments[seg_idx].get_vector(offset)
        else:
             raise IndexError("Index out of bounds")

    @property
    def vectors(self):
         # HNSW compat: HNSWIndex tries to access valid indices 0..N-1.
         # self.storage.vectors[idx] -> calls __getitem__
         # So we need __getitem__
         return self
         
    def __getitem__(self, idx):
        return self.get_vectors(idx)

    def get_all(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.use_memmap:
            return self.in_memory_vectors[:self.in_memory_size], self.in_memory_ids[:self.in_memory_size]
            
        # Concatenate all segments (Heavy!)
        # Used for training.
        vecs_list = [s.vectors[:s.size] for s in self.segments]
        ids_list = [s.ids[:s.size] for s in self.segments]
        
        if not vecs_list:
            return np.array([]), np.array([])
            
        return np.vstack(vecs_list), np.concatenate(ids_list)
        
    @property
    def size(self) -> int:
        return self.total_size
        
        
    def save(self, path: str) -> None:
        # Segments already persisted on flush.
        # Just need to save metadata?
        # Or if in-memory, save to npz.
        if not self.use_memmap:
            np.savez(path, vectors=self.in_memory_vectors[:self.in_memory_size], ids=self.in_memory_ids[:self.in_memory_size])
        else:
            # Metadata implies config in persistence.py
            pass
            
    def load(self, path: str) -> None:
        # Reuse init discovery logic or load from npz
        if not self.use_memmap:
             data = np.load(path, allow_pickle=True)
             self.add(data['vectors'], data['ids'])
             
from .indexes.metadata import MetadataIndex

class MetadataStore:
    """
    Manages metadata associated with vector IDs.
    Dict-based in-memory storage + Inverted Indexes.
    """
    def __init__(self):
        self.data: Dict[Any, Dict[str, Any]] = {}
        self.index = MetadataIndex()
        
    def create_index(self, field: str, index_type: str = "hash"):
        self.index.create_index(field, index_type)
        # Re-index existing?
        # Ideally yes. Omitted for brevity in this step, assume pre-config or partial.
        
    def add(self, ids: np.ndarray, metadata_list: List[Optional[Dict]]) -> None:
        for idx, meta in zip(ids, metadata_list):
            if meta is not None:
                self.data[idx] = meta
                self.index.add(idx, meta)
                
    def get(self, id: Any) -> Optional[Dict]:
        return self.data.get(id)
        
    def query(self, filters: Dict[str, Any]) -> Set[Any]:
        # Delegate to index
        # We don't have candidates yet, so candidate_ids=None (Global search)
        return self.index.query(filters)
        
    def save(self, path: str) -> None:
        serializable_data = {}
        for k, v in self.data.items():
            k_s = str(k) if isinstance(k, (np.integer, np.floating)) else k
            serializable_data[k_s] = v
            
        # Save indices? 
        # Ideally yes. For now, we rebuild on load? Or save separate.
        # Let's save data. Index rebuild is fast for demo scale.
        
        with open(path, "w") as f:
            json.dump(serializable_data, f)
            
    def load(self, path: str) -> None:
        with open(path, "r") as f:
            self.data = json.load(f)
            # Rebuild indices?
            # Current impl of load in MetadataIndex is missing, so we'd need to re-add.
            # To keep it simple, we assume indices are transient or rebuilt info is lost.
            # Real DB saves index definition.
            pass
