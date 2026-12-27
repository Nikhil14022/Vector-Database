import numpy as np
import shutil
import os
from src.storage import VectorStorage, MetadataStore
from src.filters import Filter

def test_storage_resize():
    print("\n--- Testing VectorStorage Resize ---")
    dim = 4
    init_cap = 2
    store = VectorStorage(dim, init_cap)
    
    # Add 3 items -> Should trigger resize to 4
    vecs = np.zeros((3, dim))
    ids = np.array([0, 1, 2])
    store.add(vecs, ids)
    
    print(f"Size: {store.size}")
    print(f"Capacity: {store.capacity}")
    
    assert store.size == 3
    assert store.capacity >= 3
    assert len(store.vectors) == store.capacity

    # Verify content
    vecs_out, ids_out = store.get_all()
    assert len(vecs_out) == 3
    assert np.array_equal(ids_out, ids)

def test_filters():
    print("\n--- Testing Filters ---")
    meta_store = MetadataStore()
    ids = [0, 1, 2, 3]
    metas = [
        {"category": "news", "price": 10},
        {"category": "sports", "price": 50},
        {"category": "news", "price": 120},
        {"category": "tech", "price": 200},
    ]
    meta_store.add(ids, metas)
    
    # Filter 1: category == news
    f1 = {"category": "news"}
    res1 = Filter.filter_candidates(ids, meta_store.data, f1)
    print(f"Filter {f1}: {res1}")
    assert set(res1) == {0, 2}
    
    # Filter 2: price > 100
    f2 = {"price": {"$gt": 100}}
    res2 = Filter.filter_candidates(ids, meta_store.data, f2)
    print(f"Filter {f2}: {res2}")
    assert set(res2) == {2, 3}
    
    # Filter 3: category == news AND price < 100
    # Current generic impl iterates keys.
    f3 = {"category": "news", "price": {"$lt": 100}}
    res3 = Filter.filter_candidates(ids, meta_store.data, f3)
    print(f"Filter {f3}: {res3}")
    assert set(res3) == {0}

if __name__ == "__main__":
    test_storage_resize()
    test_filters()
    print("Storage & Filters Verified.")
