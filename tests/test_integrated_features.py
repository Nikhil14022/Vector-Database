import numpy as np
from src.engine import VectorDB
from src.embeddings import HashingEmbedder

def test_integrated_features():
    print("Testing Integrated Features (Partitioning & Text)...")
    
    dim = 8
    embedder = HashingEmbedder(dim)
    db = VectorDB(dim, index_type="flat", metric="l2", embedder=embedder)
    
    # 1. Test Partitioning
    print("\n--- Testing Partitioning ---")
    
    # Add to Default
    v_def = np.ones((1, dim), dtype=np.float32)
    db.add(ids=["def_1"], vectors=v_def, partition="default")
    
    # Add to Partition A
    v_a = np.zeros((1, dim), dtype=np.float32) # Distinct vector
    db.add(ids=["part_a_1"], vectors=v_a, partition="partition_A")
    
    # Search Default (Should find ones)
    res_def = db.search(v_def, k=1, partition="default")
    print(f"Default Search Result: {res_def}")
    if res_def and res_def[0]['id'] == "def_1":
        print("Success: Found default data in default partition.")
    else:
        print("Failure: Default partition search wrong.")
        
    # Search Partition A (Should find zeros)
    res_a = db.search(v_a, k=1, partition="partition_A")
    print(f"Part A Search Result: {res_a}")
    if res_a and res_a[0]['id'] == "part_a_1":
        print("Success: Found Part A data in Part A.")
    else:
        print("Failure: Part A search wrong.")
        
    # Cross Search (Search A in Default -> Should fail or find def_1 with high dist)
    res_cross = db.search(v_a, k=1, partition="default")
    print(f"Cross Search (A in Default): {res_cross}")
    if not res_cross or res_cross[0]['id'] != "part_a_1":
        print("Success: Partition A data NOT in Default.")
    else:
        print("Failure: Partition leak.")
        
    # 2. Test Text Integration
    print("\n--- Testing Text Integration ---")
    texts = ["hello world", "foo bar", "test database"]
    ids = ["txt_1", "txt_2", "txt_3"]
    
    # Add texts to new partition
    db.add_texts(texts, ids, partition="text_part")
    
    # Search with Text
    query_text = "hello world"
    res_text = db.search(query_text, k=1, partition="text_part")
    
    print(f"Text Search Result: {res_text}")
    if res_text and res_text[0]['id'] == "txt_1":
        print("Success: Text search found correct doc.")
    else:
        print("Failure: Text search failed.")
        
    # Search with unrelated text
    res_unrelated = db.search("completely different", k=1, partition="text_part")
    print(f"Unrelated Search Result: {res_unrelated}")
    # Should resolve but likely high distance or different ID
    if res_unrelated and res_unrelated[0]['id'] != "txt_1": 
         # Likely txt_2 or txt_3
         print("Success: Unrelated text found different doc.")
    elif not res_unrelated:
         print("Success: No results (unexpected for dense but ok).")
    else:
         print("Check: Unrelated matched same doc (collision or small space).")

if __name__ == "__main__":
    test_integrated_features()
