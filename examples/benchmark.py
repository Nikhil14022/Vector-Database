import numpy as np
import time
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.indexes.flat import FlatIndex
from src.indexes.ivf import IVFIndex
from src.utils import set_seed

def run_benchmark():
    print("=======================================")
    print("   Deep Vector DB - Benchmark")
    print("=======================================")
    set_seed(42)
    
    DIM = 64
    N_DATA = 10000
    N_QUERY = 100
    K = 10
    
    print(f"Dataset: {N_DATA} vectors, {DIM} dim. {N_QUERY} queries.")
    
    data = np.random.rand(N_DATA, DIM).astype(np.float32)
    ids = np.arange(N_DATA)
    queries = np.random.rand(N_QUERY, DIM).astype(np.float32)
    
    # 1. Exact Search (Ground Truth)
    print("\n--- FlatIndex (Exact) ---")
    flat = FlatIndex(DIM, metric="l2")
    
    t0 = time.time()
    flat.add(data, ids)
    print(f"Build Time: {time.time()-t0:.4f}s")
    
    t0 = time.time()
    gt_dists, gt_ids = flat.search(queries, k=K)
    dt_flat = time.time() - t0
    print(f"Search Time: {dt_flat:.4f}s ({dt_flat/N_QUERY*1000:.2f} ms/query)")
    
    # 2. IVF Search
    print("\n--- IVFIndex (Approximate) ---")
    # n_clusters ~ sqrt(N) is rule of thumb, but let's use 100
    ivf = IVFIndex(DIM, n_clusters=int(np.sqrt(N_DATA)), n_probe=5, metric="l2")
    
    t0 = time.time()
    ivf.train(data)
    ivf.add(data, ids)
    print(f"Build + Train Time: {time.time()-t0:.4f}s")
    
    t0 = time.time()
    ivf_dists, ivf_ids = ivf.search(queries, k=K)
    dt_ivf = time.time() - t0
    print(f"Search Time: {dt_ivf:.4f}s ({dt_ivf/N_QUERY*1000:.2f} ms/query)")
    
    # 3. Recall Calculation
    # Measure Intersection of IDs in Top-K
    recall_sum = 0
    for i in range(N_QUERY):
        gt_set = set(gt_ids[i])
        ivf_set = set(ivf_ids[i])
        # Intersection
        match = gt_set.intersection(ivf_set)
        recall_sum += len(match)
        
    avg_recall = recall_sum / (N_QUERY * K)
    print(f"\nRecall@{K}: {avg_recall:.4f}")
    
    print(f"\nSpeedup: {dt_flat / dt_ivf:.2f}x")

if __name__ == "__main__":
    run_benchmark()
