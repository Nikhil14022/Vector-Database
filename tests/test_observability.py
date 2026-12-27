from src.observability import LatencyMonitor, RecallEvaluator
from src.indexes.flat import FlatIndex
import numpy as np
import time

def test_observability():
    print("Testing Observability Layer...")
    
    # 1. Latency Monitor
    monitor = LatencyMonitor()
    
    @monitor.measure
    def slow_func():
        time.sleep(0.1)
        return "done"
        
    slow_func()
    slow_func()
    
    stats = monitor.get_stats()
    print(f"Latency Stats: {stats}")
    if stats["avg"] >= 0.1:
        print("Success: Monitor captured latency.")
    else:
        print("Failure: Latency too low.")
        
    # 2. Recall Evaluator
    dim = 4
    n = 100
    index = FlatIndex(dim, metric="l2")
    
    vectors = np.random.rand(n, dim).astype(np.float32)
    ids = np.arange(n)
    
    index.add(vectors, ids)
    
    queries = np.random.rand(5, dim).astype(np.float32)
    
    # Flat Index should have 1.0 Recall
    recall = RecallEvaluator.compute_recall(index, vectors, ids, queries, k=5)
    print(f"Recall@5: {recall:.4f}")
    
    if recall >= 0.99:
        print("Success: Recall Evaluator correct (Flat=1.0).")
    else:
        print("Failure: Recall < 1.0 for Flat Index.")

if __name__ == "__main__":
    test_observability()
