from typing import Dict, Any, List, Set, Optional, Tuple, Union
import bisect
import collections

class HashIndex:
    """
    Inverted Index for O(1) Equality Lookups.
    Value -> Set[ID]
    """
    def __init__(self, field: str):
        self.field = field
        self.index: Dict[Any, Set[Any]] = collections.defaultdict(set)
        
    def add(self, id_val: Any, value: Any):
        if isinstance(value, list):
            for v in value:
                self.index[v].add(id_val)
        else:
            self.index[value].add(id_val)
            
    def remove(self, id_val: Any, value: Any):
        if isinstance(value, list):
            for v in value:
                if v in self.index:
                    self.index[v].discard(id_val)
                    if not self.index[v]: del self.index[v]
        else:
             if value in self.index:
                 self.index[value].discard(id_val)
                 if not self.index[value]: del self.index[value]
                 
    def query(self, value: Any) -> Set[Any]:
        return self.index.get(value, set())

class SortedIndex:
    """
    Sorted Index for O(logN) Range Lookups.
    Stores sorted list of (Value, ID).
    """
    def __init__(self, field: str):
        self.field = field
        # List of (value, id)
        self.data: List[Tuple[Any, Any]] = []
        
    def add(self, id_val: Any, value: Any):
        # Insert maintaining order
        # Assuming scalar value
        if value is None: return
        item = (value, id_val)
        bisect.insort(self.data, item)
        
    def query(self, op: str, value: Any) -> Set[Any]:
        results = set()
        if not self.data: return results
        
        # Bisection
        # We need to find pivot
        
        # Dummy item for comparison
        # (value, '') -> assuming ID comparison minimal
        
        if op == "$gt":
            # > value
            idx = bisect.bisect_right(self.data, (value, float('inf'))) # Strictly greater
            for i in range(idx, len(self.data)):
                results.add(self.data[i][1])
                
        elif op == "$lt":
            # < value
            idx = bisect.bisect_left(self.data, (value, float('-inf'))) # Strictly less
            for i in range(idx):
                results.add(self.data[i][1])
                
        elif op == "$gte":
            idx = bisect.bisect_left(self.data, (value, float('-inf'))) 
            for i in range(idx, len(self.data)):
                results.add(self.data[i][1])
                
        elif op == "$lte":
            idx = bisect.bisect_right(self.data, (value, float('inf'))) 
            for i in range(idx):
                results.add(self.data[i][1])
                
        return results

class MetadataIndex:
    """
    Manages multiple indexes for fields.
    """
    def __init__(self):
        self.hash_indexes: Dict[str, HashIndex] = {}
        self.sorted_indexes: Dict[str, SortedIndex] = {}
        
    def create_index(self, field: str, type_Str: str = "hash"):
        if type_Str == "hash":
            self.hash_indexes[field] = HashIndex(field)
        elif type_Str == "sorted":
            self.sorted_indexes[field] = SortedIndex(field)
            
    def add(self, id_val: Any, metadata: Dict[str, Any]):
        for field, index in self.hash_indexes.items():
            if field in metadata:
                index.add(id_val, metadata[field])
                
        for field, index in self.sorted_indexes.items():
            if field in metadata:
                index.add(id_val, metadata[field])
                
    def query(self, filters: Dict[str, Any], candidate_ids: Optional[Set[Any]] = None) -> Set[Any]:
        """
        Refines candidates using indexes.
        If candidate_ids is None, returns all matching from index (if possible).
        """
        # Optimizer: Intersection of all filter results.
        
        # 1. Identify which filters have indexes
        sets_to_intersect = []
        if candidate_ids is not None:
             sets_to_intersect.append(candidate_ids)
             
        for field, condition in filters.items():
            if field.startswith("$"): continue
            
            # Hash Index Check (Internal use, e.g. exact match)
            if field in self.hash_indexes and not isinstance(condition, dict):
                 res = self.hash_indexes[field].query(condition)
                 sets_to_intersect.append(res)
                 
            # Sorted Index Check (Range)
            if field in self.sorted_indexes and isinstance(condition, dict):
                for op, val in condition.items():
                    res = self.sorted_indexes[field].query(op, val)
                    sets_to_intersect.append(res)
                    
        if not sets_to_intersect:
            return candidate_ids if candidate_ids else set() # Fallback
            
        # Intersect
        # Sort by size for speed
        sets_to_intersect.sort(key=len)
        result = sets_to_intersect[0]
        for s in sets_to_intersect[1:]:
            result = result.intersection(s)
            
        return result
