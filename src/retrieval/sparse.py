from typing import List, Dict, Any, Union, Set, Tuple
import math
import collections
import re

class SparseIndex:
    """
    Inverted Index implementation using BM25 scoring.
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        
        # doc_id -> doc_len
        self.doc_lengths: Dict[Any, int] = {}
        # token -> doc_id -> freq
        self.inverted_index: Dict[str, Dict[Any, int]] = collections.defaultdict(dict)
        # Total documents
        self.total_docs = 0
        self.total_length = 0
        self.avg_length = 0.0

    def _tokenize(self, text: str) -> List[str]:
        # Simple whitespace/punctuation tokenizer
        text = text.lower()
        # Keep alphanumeric
        tokens = re.findall(r'\b\w+\b', text)
        return tokens

    def add(self, id_val: Any, text: str) -> None:
        tokens = self._tokenize(text)
        doc_len = len(tokens)
        
        if id_val in self.doc_lengths:
            # Updating existing doc? For simplicity, assume new or full overwrite logic (not implemented here fully)
            # Just subtract old length first? 
            # For now, simplistic add.
            pass

        self.doc_lengths[id_val] = doc_len
        self.total_docs += 1
        self.total_length += doc_len
        self.avg_length = self.total_length / self.total_docs
        
        counts = collections.Counter(tokens)
        for token, count in counts.items():
            self.inverted_index[token][id_val] = count

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        tokens = self._tokenize(query)
        if not tokens:
            return []
            
        # Accumulate scores: doc_id -> score
        scores = collections.defaultdict(float)
        
        for token in tokens:
            if token not in self.inverted_index:
                continue
                
            docs_with_token = self.inverted_index[token]
            df = len(docs_with_token)
            
            # IDF Calculation
            # classic idf
            idf = math.log(1 + (self.total_docs - df + 0.5) / (df + 0.5))
            
            for doc_id, freq in docs_with_token.items():
                doc_len = self.doc_lengths[doc_id]
                
                # TF Component
                num = freq * (self.k1 + 1)
                den = freq + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_length))
                
                term_score = idf * (num / den)
                scores[doc_id] += term_score
                
        # Sort and Top-K
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results = sorted_docs[:top_k]
        
        return [{"id": doc_id, "score": score} for doc_id, score in results]

    def save(self, path: str) -> None:
        import pickle
        with open(path, "wb") as f:
            pickle.dump({
                "doc_lengths": self.doc_lengths,
                "inverted_index": self.inverted_index,
                "total_docs": self.total_docs,
                "total_length": self.total_length,
                "k1": self.k1, 
                "b": self.b
            }, f)
            
    def load(self, path: str) -> None:
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.doc_lengths = data["doc_lengths"]
        self.inverted_index = data["inverted_index"]
        self.total_docs = data["total_docs"]
        self.total_length = data["total_length"]
        self.k1 = data.get("k1", 1.5)
        self.b = data.get("b", 0.75)
        if self.total_docs > 0:
            self.avg_length = self.total_length / self.total_docs
