import numpy as np
import heapq
import random
from typing import List, Dict, Any, Tuple, Optional, Set
import pickle

from .base import BaseIndex
from ..metrics import get_metric

class HNSWIndex(BaseIndex):
    """
    Hierarchical Navigable Small World (HNSW) Index.
    Graph-based approximate nearest neighbor search.
    - Uses a hierarchy of graphs (layers).
    - Top layers have sparse long-range links.
    - Bottom layer (0) has dense short-range links.
    """
    
    def __init__(self, dimension: int, M: int = 16, ef_construction: int = 100, ef_search: int = 50, metric: str = "l2", storage: Optional[Any] = None):
        super().__init__(dimension, metric)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.metric_fn = get_metric(metric)
        self.storage = storage # Reference to separate VectorStorage
        
        # Level generation parameter
        self.level_mult = 1.0 / np.log(M)
        
        # Graph Structure
        # graphs[level] is a Dict[node_idx, List[neighbor_idxs]]
        self.graphs: List[Dict[int, List[int]]] = []
        self.entry_point: Optional[int] = None
        self.max_level = -1
        
        # Data storage
        # If storage is provided, self.vectors is NOT used.
        self.vectors: List[np.ndarray] = []
        self._count = 0 
        self.external_ids: List[Any] = []
        
    def _get_random_level(self) -> int:
        r = random.random()
        return int(-np.log(r) * self.level_mult)

    def _get_vector(self, idx: int) -> np.ndarray:
        if self.storage:
            # Assumes storage treats internal index same as we do (append order)
            # storage.vectors is a numpy array or memmap
            return self.storage.vectors[idx]
        else:
            return self.vectors[idx]

    def _dist(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        # Single pair distance
        d = self.metric_fn(vec1, vec2)
        if isinstance(d, np.ndarray):
            return float(d.item())
        return float(d)

    def _search_layer(self, q_vec: np.ndarray, entry_points: List[int], ef: int, level: int) -> List[Tuple[float, int]]:
        """
        Greedy search in a specific layer.
        Returns top candidates (min-heap of distances).
        """
        # Visited set
        visited = set(entry_points)
        
        # Candidates: min-heap (distance, node_idx)
        # We want to explore closest nodes first.
        candidates = [] 
        for ep in entry_points:
            d = self._dist(q_vec, self._get_vector(ep))
            heapq.heappush(candidates, (d, ep))
            
        # Result set: max-heap (negative_dist, node_idx) to keep track of 'ef' nearest found
        # Python heapq is min-heap. So we store -dist.
        found_nearest = []
        for d, ep in candidates:
            heapq.heappush(found_nearest, (-d, ep))
            
        while candidates:
            # Extract closest candidate
            curr_dist, curr_node = heapq.heappop(candidates)
            
            # Furthest node in our current 'found' set
            furthest_found_dist = -found_nearest[0][0]
            
            # Optimization: if current candidate is worse than worst found, and we have enough, stop?
            if curr_dist > furthest_found_dist and len(found_nearest) >= ef:
                break
                
            # Explore neighbors
            graph = self.graphs[level]
            if curr_node not in graph:
                continue
                
            neighbors = graph[curr_node]
            for nb in neighbors:
                if nb not in visited:
                    visited.add(nb)
                    d_nb = self._dist(q_vec, self._get_vector(nb))
                    
                    # Update heaps
                    if len(found_nearest) < ef or d_nb < furthest_found_dist:
                        heapq.heappush(candidates, (d_nb, nb))
                        heapq.heappush(found_nearest, (-d_nb, nb))
                        
                        if len(found_nearest) > ef:
                            heapq.heappop(found_nearest)
                            furthest_found_dist = -found_nearest[0][0]
                            
        # Convert max-heap back to sorted list [(dist, idx)]
        result = [(-d, idx) for d, idx in found_nearest]
        result.sort() # Sort by distance asc
        return result

    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        ids = np.asarray(ids)
        self.validate_input(vectors)
        
        for i in range(len(vectors)):
            self._add_one(vectors[i], ids[i])
            
    def _add_one(self, vector: np.ndarray, ext_id: Any) -> None:
        # Determine level
        level = self._get_random_level()
        
        # Internal Index
        idx = self._count
        self._count += 1
        
        if not self.storage:
            self.vectors.append(vector)
            
        self.external_ids.append(ext_id)
        
        # Initialize graphs if needed
        while len(self.graphs) <= level:
            self.graphs.append({})
            
        if self.entry_point is None:
            # First element
            self.entry_point = idx
            self.max_level = level
            # Add to all levels up to its level
            for l in range(level + 1):
                self.graphs[l][idx] = []
            return
            
        # Search from max_level down to level + 1
        curr_obj = self.entry_point
        curr_dist = self._dist(vector, self._get_vector(curr_obj))
        
        for l in range(self.max_level, level, -1):
            # Greedy search for 1 nearest neighbor (ef=1) to descend
            # Could optimize: just traverse neighbors while improvement
            changed = True
            while changed:
                changed = False
                if curr_obj not in self.graphs[l]: break
                neighbors = self.graphs[l][curr_obj]
                for nb in neighbors:
                    d = self._dist(vector, self._get_vector(nb))
                    if d < curr_dist:
                        curr_dist = d
                        curr_obj = nb
                        changed = True
        
        # Connect/Add logic
        # 1. For layers above max_level (if any), add idx as isolated node
        for l in range(level, self.max_level, -1):
             self.graphs[l][idx] = []
             
        # 2. For layers from min(level, max_level) down to 0, search and connect
        top_connect_level = min(level, self.max_level)
        
        for l in range(top_connect_level, -1, -1):
            # Search layer with ef_construction
            found = self._search_layer(vector, [curr_obj], self.ef_construction, l)
            
            # Select M neighbors
            # Heuristic: just closest
            neighbors = [n for d, n in found[:self.M]]
            
            # Add edges
            self.graphs[l][idx] = neighbors
            
            # Add back-edges
            for nb in neighbors:
                if nb not in self.graphs[l]:
                     # Should not happen if logic is correct
                     print(f"Warning: neighbor {nb} not in graph at level {l}")
                     continue
                self.graphs[l][nb].append(idx)
                
                # Prune connections of neighbor
                if len(self.graphs[l][nb]) > self.M:
                    # Re-evaluate neighbors
                    nbs = self.graphs[l][nb]
                    # Sort by distance
                    nbs_dists = [(self._dist(self._get_vector(nb), self._get_vector(n)), n) for n in nbs]
                    nbs_dists.sort()
                    self.graphs[l][nb] = [n for d, n in nbs_dists[:self.M]]
            
            # Update entry point for next layer (closest found)
            if found:
                curr_obj = found[0][1]
                
        # Update global entry point if new node is at higher level
        if level > self.max_level:
            self.max_level = level
            self.entry_point = idx

    def search(self, query: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        query = np.asarray(query, dtype=np.float32)
        single_query = False
        if query.ndim == 1:
            query = query[None, :]
            single_query = True
            
        batch_dists = []
        batch_ids = []
        
        for q_vec in query:
            if self.entry_point is None:
                batch_dists.append(np.array([]))
                batch_ids.append(np.array([]))
                continue
                
            curr_obj = self.entry_point
            curr_dist = self._dist(q_vec, self._get_vector(curr_obj))
            
            # Top-down descent
            for l in range(self.max_level, 0, -1):
                changed = True
                while changed:
                    changed = False
                    if curr_obj not in self.graphs[l]: break
                    neighbors = self.graphs[l][curr_obj]
                    for nb in neighbors:
                        d = self._dist(q_vec, self._get_vector(nb))
                        if d < curr_dist:
                            curr_dist = d
                            curr_obj = nb
                            changed = True
                            
            # Layer 0 Search
            found = self._search_layer(q_vec, [curr_obj], self.ef_search, 0)
            
            # Get Top-K
            top_k = found[:k]
            dists = np.array([d for d, n in top_k])
            idxs = [n for d, n in top_k]
            ids = np.array([self.external_ids[i] for i in idxs])
            
            batch_dists.append(dists)
            batch_ids.append(ids)
            
        batch_dists = np.array(batch_dists, dtype=object) # ragged if k differs? No
        if len(batch_ids) > 0 and len(batch_ids[0]) > 0:
             # Standardize array if possible
             pass
             
        if single_query:
            return batch_dists[0], batch_ids[0]
        return batch_dists, batch_ids

    def save(self, path: str) -> None:
        # Pickle structure
        data = {
            "dimension": self.dimension,
            "metric": self.metric,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "graphs": self.graphs,
            "entry_point": self.entry_point,
            "max_level": self.max_level,
            "vectors": self.vectors,
            "external_ids": self.external_ids
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
            
    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
            
        self.dimension = data["dimension"]
        self.metric = data["metric"]
        self.M = data["M"]
        self.ef_construction = data["ef_construction"]
        self.ef_search = data["ef_search"]
        self.graphs = data["graphs"]
        self.entry_point = data["entry_point"]
        self.max_level = data["max_level"]
        self.vectors = data["vectors"]
        self.external_ids = data["external_ids"]
        self.level_mult = 1.0 / np.log(self.M)
