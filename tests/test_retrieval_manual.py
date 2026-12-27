from src.indexes.flat import FlatIndex
from src.engine import VectorDB
from src.retrieval.sparse import SparseIndex
from src.retrieval.hybrid import HybridSearcher
from src.retrieval.rerank import Reranker
import numpy as np
import os

def test_retrieval():
    print("Testing Retrieval Layer...")
    
    # Setup
    dim = 4
    db = VectorDB(dim, index_type="flat")
    sparse = SparseIndex()
    
    # Data
    docs = [
        ("The quick brown fox", [0.1, 0.2, 0.3, 0.4]),
        ("Jumped over the lazy dog", [0.4, 0.3, 0.2, 0.1]),
        ("The fox is quick", [0.1, 0.2, 0.3, 0.5]), # Similar to first
        ("Apples are red", [0.9, 0.9, 0.9, 0.9])
    ]
    
    ids = [0, 1, 2, 3]
    vectors = np.array([d[1] for d in docs])
    
    # Add to DB
    db.add(ids, vectors, metadata=[{"text": d[0]} for d in docs])
    
    # Add to Sparse
    for i, (text, _) in zip(ids, docs):
        sparse.add(i, text)
        
    print("Indexing Complete.")
    
    searcher = HybridSearcher(db, sparse)
    
    # 1. Sparse Search
    print("\n--- Sparse Search Only ('fox') ---")
    res_s = sparse.search("fox")
    for r in res_s:
        print(f"ID: {r['id']}, Score: {r['score']:.4f}, Text: {docs[r['id']][0]}")
        
    # 2. Hybrid Search
    print("\n--- Hybrid Search ('fox' + vector[0]) ---")
    # Query vector close to doc[0]
    q_vec = [0.1, 0.2, 0.3, 0.4]
    res_h = searcher.search(vector_query=q_vec, text_query="fox", alpha=0.5)
    for r in res_h:
        print(f"ID: {r['id']}, Score: {r['score']:.4f}, Text: {docs[r['id']][0]}")
        
    # 3. Rerank
    print("\n--- Rerank (Exact L2) ---")
    # Mock lookup
    vec_map = {i: vectors[i] for i in ids}
    # Reranker expects candidates
    res_rr = Reranker.rerank(np.array(q_vec), res_h, vec_map, lambda u, v: np.linalg.norm(u-v))
    for r in res_rr:
        print(f"ID: {r['id']}, Re-Score (L2): {r['score']:.4f}")

if __name__ == "__main__":
    test_retrieval()
