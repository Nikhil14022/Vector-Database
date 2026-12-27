import numpy as np
import os
from typing import Optional, Tuple

class Segment:
    """
    Represents a single fixed-size storage segment (chunk).
    Backed by a membounded ID range.
    """
    def __init__(self, base_path: str, segment_id: int, capacity: int, dimension: int):
        self.segment_id = segment_id
        self.capacity = capacity
        self.dimension = dimension
        
        # Paths
        self.vec_path = f"{base_path}_seg{segment_id}.vec"
        self.id_path = f"{base_path}_seg{segment_id}.ids.npy"
        
        self.size = 0
        
        # Initialize Memmap
        # If exists, load size? 
        # For simplicity, we assume we load metadata externally or check file size
        
        if os.path.exists(self.vec_path):
            existing_size = os.path.getsize(self.vec_path)
            # Size in entries
            bytes_per_row = dimension * 4 # float32
            # Memmap is fixed capacity usually, or dynamic? Requirement said "Segment-Based... Fixed Max Size"
            # So file might be full capacity or just used.
            # Let's assume file is always CAPACITY size for memmap simplicity.
            # Or we can append. Memmap append is hard. Fixed size is easier.
            self.size = existing_size // bytes_per_row
            if self.size > capacity:
                # Should not happen if fixed
                pass
                
        # Open Memmap
        # Create dir if needed
        dir_name = os.path.dirname(base_path)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name)
            
        mode = 'r+' if os.path.exists(self.vec_path) else 'w+'
        
        self.vectors = np.memmap(
            self.vec_path, dtype=np.float32, mode=mode, shape=(self.capacity, self.dimension)
        )
        
        # IDs - simplify as separate file or numpy array in memory?
        # Requirement: "Persistence". Arrays in memory are lost.
        # So persistence needs to load them.
        # Let's simple use .npy for IDs or another memmap (object type memmap is tricky).
        # We'll use a standard pickle or npy for IDs, updated on save/flush.
        # For pure memmap speed, IDs usually in-memory and flushed periodically.
        
        self.ids = np.zeros(self.capacity, dtype=object)
        
        # Load IDs if exist
        if os.path.exists(self.id_path):
            loaded_ids = np.load(self.id_path, allow_pickle=True)
            n = len(loaded_ids)
            self.ids[:n] = loaded_ids
            # Ensure size consistency logic if mixed
            self.size = n
            
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> int:
        """
        Adds vectors to this segment. Returns number added.
        """
        n = len(vectors)
        if n == 0: return 0
        
        remaining = self.capacity - self.size
        to_add = min(n, remaining)
        
        if to_add > 0:
            start = self.size
            end = self.size + to_add
            
            self.vectors[start:end] = vectors[:to_add]
            self.ids[start:end] = ids[:to_add]
            
            self.size += to_add
            self.flush()
            
        return to_add

    def is_full(self) -> bool:
        return self.size >= self.capacity
        
    def get_vector(self, idx: int) -> np.ndarray:
        return self.vectors[idx]
        
    def flush(self):
        self.vectors.flush()
        # Save IDs
        np.save(self.id_path, self.ids[:self.size])

    def close(self):
        # Best effort close
        del self.vectors
        # IDs are in memory, flushed to disk
