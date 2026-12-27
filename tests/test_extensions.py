import numpy as np
import shutil
import os
import sys

from src.indexes.hnsw import HNSWIndex
from src.indexes.pq_index import PQIndex
from src.storage import VectorStorage
from src.utils import set_seed

def test_hnsw():
    print("\n--- Testing HNSW Index ---")
    set_seed(42)
    dim = 8
    N = 100
    M = 4
    
    vectors = np.random.rand(N, dim).astype(np.float32)
    ids = np.arange(N)
    
    index = HNSWIndex(dimension=dim, M=M, ef_construction=20, ef_search=10, metric="l2")
    index.add(vectors, ids)
    
    # Search for known vector
    query = vectors[0]
    dists, res_ids = index.search(query, k=5)
    
    print(f"HNSW Search: {res_ids}")
    print(f"Dists: {dists}")
    
    assert res_ids[0] == 0, "HNSW failed to find exact match at rank 1"
    assert np.isclose(dists[0], 0.0)

def test_pq():
    print("\n--- Testing PQ Index ---")
    set_seed(42)
    dim = 16
    m = 4 # 4 sub-vectors of dim 4
    N = 300 # Need > 256 for optimal generic KMeans, but our impl allows less (dupes centroids)
    
    vectors = np.random.rand(N, dim).astype(np.float32)
    ids = np.arange(N)
    
    index = PQIndex(dimension=dim, m=m, n_bits=8, metric="l2")
    
    # Train
    index.train(vectors)
    assert index.is_trained
    
    # Add
    index.add(vectors, ids)
    
    # Search
    query = vectors[0]
    dists, res_ids = index.search(query, k=5)
    
    print(f"PQ Search ids: {res_ids}")
    print(f"PQ Approx Dists: {dists}")
    
    # PQ is approximate, so 0 might not be exactly 0.0, but should be close/top.
    # If 0 is in top 5, it's good.
    found = 0 in res_ids
    print(f"Target found in top-5: {found}")
    assert found, "PQ failed to recall target ID"

def test_memmap_storage():
    print("\n--- Testing Memmap Storage ---")
    path = "test_memmap.dat"
    if os.path.exists(path):
        os.remove(path)
        
    dim = 4
    store = VectorStorage(dim, initial_capacity=5, use_memmap=True, memmap_path=path)
    
    vecs = np.random.rand(3, dim).astype(np.float32)
    ids = np.array(["a", "b", "c"])
    
    store.add(vecs, ids)
    assert store.size == 3
    assert os.path.exists(path)
    
    # Verify content read
    read_vecs = store.get_vectors(slice(0, 3))
    assert np.allclose(read_vecs, vecs)
    
    # Test Resize
    # Add more to trigger resize (cap=5 -> cap=10)
    more_vecs = np.random.rand(3, dim).astype(np.float32)
    more_ids = np.array(["d", "e", "f"])
    store.add(more_vecs, more_ids)
    
    assert store.size == 6
    assert store.capacity >= 6
    
    # Check if new file created (test_memmap_10.dat or similar)
    # The storage updates self.memmap_path
    new_path = store.memmap_path
    print(f"New Memmap Path: {new_path}")
    assert os.path.exists(new_path)
    assert new_path != path
    
    # Cleanup (del store to maybe release lock?)
    fn = store.vectors.filename
    del store
    # Attempt cleanup
    try:
        if os.path.exists(fn): os.remove(fn)
        if os.path.exists(path): os.remove(path) 
    except:
        pass

if __name__ == "__main__":
    test_hnsw()
    test_pq()
    test_memmap_storage()
    print("Extensions Verified.")
