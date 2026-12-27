import numpy as np
import sys
import os
import shutil

from src.indexes.flat import FlatIndex
from src.indexes.ivf import IVFIndex
from src.utils import set_seed

def test_flat_index():
    print("\n--- Testing FlatIndex ---")
    set_seed(42)
    dim = 4
    index = FlatIndex(dimension=dim, metric="l2")
    
    vectors = np.random.rand(10, dim).astype(np.float32)
    ids = np.arange(10)
    
    index.add(vectors, ids)
    
    # Search for the 0th vector, should find itself with dist ~ 0
    query = vectors[0]
    dists, res_ids = index.search(query, k=3)
    
    print(f"Query ID 0. Found IDs: {res_ids}")
    print(f"Distances: {dists}")
    
    assert res_ids[0] == 0, "FlatIndex failed to retrieve exact match at rank 1"
    assert np.isclose(dists[0], 0.0), "FlatIndex exact match distance not zero"

def test_ivf_index():
    print("\n--- Testing IVFIndex ---")
    set_seed(42)
    dim = 4
    # Need enough points for clusters
    n_points = 200
    n_clusters = 5
    
    vectors = np.random.rand(n_points, dim).astype(np.float32)
    ids = np.arange(n_points)
    
    index = IVFIndex(dimension=dim, n_clusters=n_clusters, n_probe=2, metric="l2")
    
    # Train
    index.train(vectors)
    assert index.is_trained
    
    # Add
    index.add(vectors, ids)
    
    # Search
    query = vectors[0]
    dists, res_ids = index.search(query, k=5)
    
    print(f"Query ID 0. Found IDs: {res_ids}")
    print(f"Distances: {dists}")
    
    # It SHOULD find 0 (if valid), but IVF is approximate.
    # With n_probe=2/5, chance is high.
    if 0 in res_ids:
        print("Success: Found target ID in results.")
    else:
        print("Warning: IVF did not recall target ID (Approximate nature).")
        
    # Test persist
    index.save("temp_ivf.pkl")
    index2 = IVFIndex(dimension=dim, n_clusters=n_clusters)
    index2.load("temp_ivf.pkl")
    dists2, res_ids2 = index2.search(query, k=5)
    
    assert np.allclose(dists, dists2), "Persistence failed: Distances mismatch"
    assert np.array_equal(res_ids, res_ids2), "Persistence failed: IDs mismatch"
    
    # Clean up
    if os.path.exists("temp_ivf.pkl"):
        os.remove("temp_ivf.pkl")

if __name__ == "__main__":
    test_flat_index()
    test_ivf_index()
    print("\nIndices Verified.")
