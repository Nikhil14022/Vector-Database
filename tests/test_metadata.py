from src.storage import MetadataStore
import numpy as np

def test_metadata():
    print("Testing Metadata Index...")
    store = MetadataStore()
    
    # 1. Setup Indexes
    store.create_index("category", "hash")
    store.create_index("price", "sorted")
    
    # 2. Add Data
    ids = [0, 1, 2, 3, 4]
    meta = [
        {"category": "news", "price": 10.5},
        {"category": "sports", "price": 20.0},
        {"category": "news", "price": 5.0},
        {"category": "tech", "price": 100.0},
        {"category": "news", "price": 15.0} # Target
    ]
    store.add(ids, meta)
    
    # 3. Query: Category=news AND Price > 10
    # Matches: ID 0 (10.5 > 10), ID 4 (15.0 > 10). ID 2 is 5.0 (fail).
    print("Query: category='news' AND price > 10")
    filters = {
        "category": "news",
        "price": {"$gt": 10}
    }
    
    result_ids = store.query(filters)
    print(f"Results: {result_ids}")
    
    expected = {0, 4}
    if result_ids == expected:
        print("Success: Correct IDs returned.")
    else:
        print(f"Failure: Expected {expected}, got {result_ids}")
        
    # 4. Query: Price < 20 (Sorted Index only)
    # Matches: 0 (10.5), 2 (5.0), 4 (15.0). (ID 1 is 20, ID 3 is 100)
    print("Query: price < 20")
    filters2 = {"price": {"$lt": 20}}
    res2 = store.query(filters2)
    print(f"Results: {res2}")
    
    expected2 = {0, 2, 4}
    if res2 == expected2:
        print("Success: Sorted Index Correct.")
    else:
        print(f"Failure: Expected {expected2}, got {res2}")

if __name__ == "__main__":
    test_metadata()
