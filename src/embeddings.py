import numpy as np
import hashlib
import re
from typing import List, Dict, Any, Optional, Tuple, Union
import collections

class BaseEmbedder:
    def __init__(self, dimension: int):
        self.dimension = dimension
        
    def embed_text(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        return np.array([self.embed_text(t) for t in texts])

class HashingEmbedder(BaseEmbedder):
    """
    Deterministic methods to convert text to vectors without ML models.
    Uses Hashing Trick.
    """
    def __init__(self, dimension: int):
        super().__init__(dimension)
        
    def embed_text(self, text: str) -> np.ndarray:
        # Tokenize
        tokens = re.findall(r'\b\w+\b', text.lower())
        vec = np.zeros(self.dimension, dtype=np.float32)
        
        if not tokens:
            return vec
            
        for token in tokens:
            # Stable hash
            h = int(hashlib.md5(token.encode('utf-8')).hexdigest(), 16)
            idx = h % self.dimension
            # Simple frequency or signed hashing
            # Signed h to avoid collisions adding up
            sign = 1 if (h % 2 == 0) else -1
            vec[idx] += sign
            
        # Normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
            
        return vec

class EmbeddingCache:
    """
    LRU Cache for Embeddings.
    """
    def __init__(self, embedder: BaseEmbedder, capacity: int = 1000):
        self.embedder = embedder
        self.capacity = capacity
        # text -> vector
        self.cache: collections.OrderedDict = collections.OrderedDict()
        
    def embed_text(self, text: str) -> np.ndarray:
        if text in self.cache:
            # Move to end (MRU)
            self.cache.move_to_end(text)
            return self.cache[text]
            
        vec = self.embedder.embed_text(text)
        self.cache[text] = vec
        
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False) # Pop first (LRU)
            
        return vec
        
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        return np.array([self.embed_text(t) for t in texts])

class Chunker:
    """
    Splits text into chunks and maintains Parent-Child context.
    """
    def __init__(self, window_size: int = 50, overlap: int = 10):
        self.window_size = window_size
        self.overlap = overlap
        
    def chunk(self, text: str) -> List[Tuple[str, int]]:
        """
        Returns list of (chunk_text, order_index).
        """
        words = re.findall(r'\S+', text) # Simple word split
        chunks = []
        step = self.window_size - self.overlap
        
        if len(words) <= self.window_size:
            return [(text, 0)]
            
        for i in range(0, len(words), step):
            segment = words[i : i + self.window_size]
            chunk_str = " ".join(segment)
            chunks.append((chunk_str, i))
            
        return chunks
