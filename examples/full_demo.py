import numpy as np
import shutil
import os
import sys

# Add src to path if running directly
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.engine import VectorDB
from src.utils import set_seed, normalize_vector

def run_demo():
    print("=======================================")
    print("   Deep Vector DB - Full Demo")
    print("=======================================")
    
    set_seed(42)
    DB_PATH = "demo_db_storage"
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
        
    # Parameters
    DIM = 128
    N_VEC = 2000
    N_QUERY = 5
    
    print(f"\n[1] Generating {N_VEC} random vectors (dim={DIM})...")
    vectors = np.random.rand(N_VEC, DIM).astype(np.float32)
    ids = [f"vec_{i}" for i in range(N_VEC)]
    
    # Metadata: Categories 'A', 'B', 'C'
    categories = ['A', 'B', 'C']
    prices = np.random.randint(10, 200, size=N_VEC)
    metadata = [
        {"category": categories[i % 3], "price": int(prices[i])} 
        for i in range(N_VEC)
    ]
    
    # --- Exact Search (Flat) ---
    print("\n[2] Initializing Flat Index (Exact Search)...")
    db = VectorDB(DIM, index_type="flat", metric="l2")
    
    print("   Adding data...")
    db.add(ids, vectors, metadata)
    
    query = np.random.rand(DIM).astype(np.float32)
    
    print("   Searching Top-3 (Exact)...")
    results = db.search(query, k=3)
    for r in results:
        print(f"     ID: {r['id']}, Score (L2): {r['score']:.4f}, Meta: {r['metadata']}")
        
    print("   Searching Top-3 with Filter (category='A', price < 100)...")
    filters = {"category": "A", "price": {"$lt": 100}}
    res_filt = db.search(query, k=3, filters=filters)
    for r in res_filt:
        print(f"     ID: {r['id']}, Score: {r['score']:.4f}, Meta: {r['metadata']}")
        
    print("\n[3] Saving DB to disk...")
    db.save(DB_PATH)
    print("   Saved.")
    
    # --- IVF Search ---
    print("\n[4] Reloading as New Instance...")
    db2 = VectorDB.load(DB_PATH)
    assert db2.count() == N_VEC
    
    print("\n[5] Rebuilding Index as IVF (Approximate)...")
    # For demo, we create a NEW DB with IVF to show the difference, 
    # or we can train IVF on existing data if we supported dynamic switch.
    # We will create a new IVF DB and feed it the same data.
    
    db_ivf = VectorDB(DIM, index_type="ivf", metric="l2", n_clusters=20, n_probe=5)
    print("   Adding same data to IVF...")
    db_ivf.add(ids, vectors, metadata) # This should trigger auto-train
    
    print("   Searching IVF Top-3...")
    res_ivf = db_ivf.search(query, k=3)
    for r in res_ivf:
        print(f"     ID: {r['id']}, Score: {r['score']:.4f}")
        
    # Compare with Exact
    exact_top1 = results[0]['id']
    ivf_top1 = res_ivf[0]['id'] if res_ivf else "None"
    
    print(f"\n   Exact Top-1: {exact_top1}")
    print(f"   IVF Top-1:   {ivf_top1}")
    print(f"   Match: {exact_top1 == ivf_top1}")
    
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
    print("\nDemo Completed Successfully.")

if __name__ == "__main__":
    run_demo()
