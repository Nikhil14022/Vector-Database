from src.embeddings import HashingEmbedder, EmbeddingCache, Chunker
import numpy as np

def test_embeddings():
    print("Testing Embeddings Layer...")
    
    dim = 8
    embedder = HashingEmbedder(dim)
    
    # 1. Determinism
    text = "Hello world"
    v1 = embedder.embed_text(text)
    v2 = embedder.embed_text(text)
    
    if np.allclose(v1, v2):
        print("Success: Embedder is deterministic.")
    else:
        print("Failure: Embedder returns different vectors.")
        
    print(f"Vector: {v1}")
    
    # 2. Cache
    cache = EmbeddingCache(embedder, capacity=2)
    # Fill cache
    cache.embed_text("A")
    cache.embed_text("B")
    # Access A (Make MRU)
    cache.embed_text("A")
    # Add C (Should evict B, since A was just used)
    cache.embed_text("C")
    
    if "A" in cache.cache and "C" in cache.cache and "B" not in cache.cache:
         print("Success: Cache LRU logic works.")
    else:
         print(f"Failure: Cache content: {list(cache.cache.keys())}")
         
    # 3. Chunker
    chunker = Chunker(window_size=4, overlap=1)
    # "one two three four five six" -> 
    # [one two three four], [four five six] (overlap 'four')
    doc = "one two three four five six"
    chunks = chunker.chunk(doc)
    
    print("Chunks:")
    for c in chunks:
        print(c)
        
    if len(chunks) == 2:
        print("Success: Chunker splits correctly.")
    else:
        print(f"Failure: Expected 2 chunks, got {len(chunks)}")

if __name__ == "__main__":
    test_embeddings()
