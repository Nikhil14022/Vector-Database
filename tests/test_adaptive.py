from src.indexes.adaptive import AdaptiveIndex
from src.storage import VectorStorage
import numpy as np
import shutil
import os

def test_adaptive():
    print("Testing Adaptive Index...")
    
    dim = 8
    # Use Memmap storage to test integration
    storage_path = "tests/temp_storage_adaptive.dat"
    if os.path.exists(storage_path):
        os.remove(storage_path)
        
    storage = VectorStorage(dim, use_memmap=True, memmap_path=storage_path)
    index = AdaptiveIndex(dim, metric="l2", storage=storage)
    
    # 1. Add small batch (50)
    print("Adding 50 vectors (Threshold 100)...")
    v1 = np.random.rand(50, dim).astype(np.float32)
    ids1 = np.arange(50)
    storage.add(v1, ids1)
    index.add(v1, ids1)
    
    if not index.is_hnsw:
        print("Success: Index is still Flat.")
    else:
        print("Failure: Index promoted too early.")
        
    # 2. Add triggering batch (60) -> Total 110
    print("Adding 60 vectors...")
    v2 = np.random.rand(60, dim).astype(np.float32)
    ids2 = np.arange(50, 110)
    storage.add(v2, ids2)
    index.add(v2, ids2)
    
    if index.is_hnsw:
        print("Success: Index promoted to HNSW.")
    else:
        print("Failure: Index did not promote.")
        
    # 3. Search
    print("Performing Search...")
    q = np.random.rand(1, dim).astype(np.float32)
    dists, ids = index.search(q, k=5)
    print(f"Results: {ids}")
    
    # Cleanup
    del storage.vectors # Close memmap
    if os.path.exists(storage_path):
        os.remove(storage_path)

if __name__ == "__main__":
    test_adaptive()
