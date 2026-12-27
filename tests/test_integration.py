import numpy as np
import shutil
import os
from src.engine import VectorDB
from src.utils import set_seed

DB_PATH = "test_db_persist"

def setup_teardown():
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

def test_engine_end_to_end():
    print("\n--- Testing VectorDB End-to-End ---")
    setup_teardown()
    set_seed(42)
    
    dim = 4
    db = VectorDB(dim, index_type="flat", metric="l2")
    
    # 1. Add Data
    vectors = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], dtype=float)
    ids = ["a", "b", "c", "d"]
    metas = [
        {"cat": "x"}, {"cat": "y"}, {"cat": "x"}, {"cat": "z"}
    ]
    
    db.add(ids, vectors, metas)
    assert db.count() == 4
    
    # 2. Search exact
    query = [1, 0, 0, 0]
    res = db.search(query, k=2)
    print(f"Search [1,0,0,0]: {res}")
    assert res[0]['id'] == "a"
    assert res[0]['score'] == 0.0
    
    # 3. Search with Filter
    # Search for [1,0,0,0] but filter cat='y' -> Should find "b" (L2 dist sqrt(2) ~ 1.414)
    # "a" has cat="x", so it should be filtered out.
    
    res_filt = db.search(query, k=2, filters={"cat": "y"})
    print(f"Search Filtered (cat='y'): {res_filt}")
    assert res_filt[0]['id'] == "b"
    assert np.isclose(res_filt[0]['score'], 1.41421356)
    
    # 4. Persistence
    print("Saving DB...")
    db.save(DB_PATH)
    
    print("Loading DB...")
    db2 = VectorDB.load(DB_PATH)
    res2 = db2.search(query, k=1)
    
    assert res2[0]['id'] == "a"
    assert db2.count() == 4
    
    setup_teardown()

if __name__ == "__main__":
    test_engine_end_to_end()
    print("End-to-End Test Passed.")
