from typing import Dict, Any, List, Callable

class Filter:
    """
    Base Filter class.
    Format: {"field": "category", "op": "eq", "value": "news"}
    """
    @staticmethod
    def apply(metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """
        Evaluates if metadata matches the filter.
        
        Filter Schema (Simple):
        {
            "field_name": "value",                 # Implicit Equals
            "price": {"$gt": 100},                 # Operator syntax
            "$and": [ ... ],                       # (Optional) Logical operators
        }
        
        Current Implementation supports:
        1. Simple Key-Value (Equality)
        2. Simple Range operators ($gt, $lt, $gte, $lte, $eq, $ne)
        """
        if not metadata:
            return False
            
        for field, condition in filters.items():
            if field.startswith("$"):
                # Handle logical ops if we want to expand later
                continue
                
            val = metadata.get(field)
            
            if isinstance(condition, dict):
                # Operator checks
                for op, criteria in condition.items():
                    if op == "$gt":
                        if not (val > criteria): return False
                    elif op == "$lt":
                        if not (val < criteria): return False
                    elif op == "$gte":
                        if not (val >= criteria): return False
                    elif op == "$lte":
                        if not (val <= criteria): return False
                    elif op == "$eq":
                        if not (val == criteria): return False
                    elif op == "$ne":
                        if not (val != criteria): return False
                    elif op == "$in":
                        if not (val in criteria): return False
            else:
                # Direct equality
                if val != condition:
                    return False
                    
        return True

    @staticmethod
    def filter_candidates(ids: List[Any], metadata_store: Dict[Any, Dict], filters: Dict[str, Any]) -> List[Any]:
        """
        Filters a list of IDs based on metadata.
        """
        if not filters:
            return ids
            
        passed_ids = []
        for id_val in ids:
            meta = metadata_store.get(id_val)
            if meta and Filter.apply(meta, filters):
                passed_ids.append(id_val)
            elif not meta and not filters: 
                # If no meta but no filter -> Pass? 
                # If filter exists but no meta -> Fail.
                pass
                
        return passed_ids
