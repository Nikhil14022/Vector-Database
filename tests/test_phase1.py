import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from metrics import euclidean_distance, cosine_similarity, manhattan_distance, get_metric
from utils import normalize_vector, set_seed

def test_metrics():
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0])
    
    # L2
    d = euclidean_distance(v1, v2)
    print(f"L2([1,0,0], [0,1,0]) = {d} (Expected ~1.414)")
    assert np.isclose(d, 1.41421356), "L2 failed"

    # Cosine
    s = cosine_similarity(v1, v2)
    print(f"Cosine([1,0,0], [0,1,0]) = {s} (Expected 0.0)")
    assert np.isclose(s, 0.0), "Cosine failed"
    
    s_same = cosine_similarity(v1, v1)
    print(f"Cosine([1,0,0], [1,0,0]) = {s_same} (Expected 1.0)")
    assert np.isclose(s_same, 1.0), "Cosine identity failed"

    # Manhattan
    m = manhattan_distance(v1, v2)
    print(f"L1([1,0,0], [0,1,0]) = {m} (Expected 2.0)")
    assert np.isclose(m, 2.0), "L1 failed"

def test_utils():
    v = np.array([3.0, 4.0])
    norm_v = normalize_vector(v)
    print(f"Normalize([3,4]) = {norm_v} (Expected [0.6, 0.8])")
    assert np.allclose(norm_v, [0.6, 0.8]), "Normalization failed"

    set_seed(42)
    r1 = np.random.rand(3)
    set_seed(42)
    r2 = np.random.rand(3)
    print(f"Random consistency: {np.allclose(r1, r2)}")
    assert np.allclose(r1, r2), "Seeding failed"

if __name__ == "__main__":
    test_metrics()
    test_utils()
    print("All Phase 1 tests passed!")
