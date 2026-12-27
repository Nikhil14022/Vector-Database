import numpy as np
from typing import Dict, Callable, Union

def validate_dimensions(v1: np.ndarray, v2: np.ndarray) -> None:
    d1 = v1.shape[-1]
    d2 = v2.shape[-1]
    if d1 != d2:
        raise ValueError(f"Dimension mismatch: {d1} != {d2}")

def euclidean_distance(v1: np.ndarray, v2: np.ndarray) -> Union[float, np.ndarray]:
    """
    Computes Euclidean (L2) distance.
    NOTE: This is strictly element-wise or standard broadcasting.
    To compute Pairwise distance matrix between (N, D) and (M, D), 
    one input must be reshaped to (N, 1, D).
    """
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)
    validate_dimensions(v1, v2)
    
    # Standard broadcast or elementwise
    return np.linalg.norm(v1 - v2, axis=-1)

def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> Union[float, np.ndarray]:
    """
    Computes Cosine Similarity.
    Auto-detects pairwise request if shapes are (N, D) and (M, D) with N!=M.
    But for safety, relies on standard np.inner behavior.
    """
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)
    validate_dimensions(v1, v2)
    
    # Norms
    norm_v1 = np.linalg.norm(v1, axis=-1, keepdims=True) if v1.ndim > 1 else np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2, axis=-1, keepdims=True) if v2.ndim > 1 else np.linalg.norm(v2)
    
    norm_v1 = np.maximum(norm_v1, 1e-12)
    norm_v2 = np.maximum(norm_v2, 1e-12)
    
    # Dot Product
    # If 1D vs 1D -> scalar
    if v1.ndim == 1 and v2.ndim == 1:
        return np.inner(v1, v2) / (norm_v1 * norm_v2)
        
    # If 2D (N, D) vs 2D (M, D) -> (N, M)
    if v1.ndim == 2 and v2.ndim == 2:
        dot = np.inner(v1, v2) # (N, M)
        # Denom: (N, 1) * (M, 1) -> (N, 1) * (1, M) -> (N, M)
        # We need to transpose norm_v2
        denom = norm_v1 * norm_v2.T
        return dot / denom
        
    # If (N, D) vs (D,) -> (N,)
    if v1.ndim == 2 and v2.ndim == 1:
        dot = np.inner(v1, v2)
        # norm_v1 (N, 1), norm_v2 scalar
        return dot / (norm_v1.squeeze() * norm_v2)

    # If (D,) vs (M, D) -> (M,)
    if v1.ndim == 1 and v2.ndim == 2:
        dot = np.inner(v1, v2)
        return dot / (norm_v1 * norm_v2.squeeze())
        
    return np.inner(v1, v2) / (norm_v1 * norm_v2) # Fallback

def inner_product(v1: np.ndarray, v2: np.ndarray) -> Union[float, np.ndarray]:
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)
    validate_dimensions(v1, v2)
    return np.inner(v1, v2)

def manhattan_distance(v1: np.ndarray, v2: np.ndarray) -> Union[float, np.ndarray]:
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)
    validate_dimensions(v1, v2)
    return np.sum(np.abs(v1 - v2), axis=-1)

METRIC_REGISTRY = {
    "l2": euclidean_distance,
    "euclidean": euclidean_distance,
    "cosine": cosine_similarity,
    "inner_product": inner_product,
    "dot": inner_product,
    "l1": manhattan_distance,
    "manhattan": manhattan_distance
}

def get_metric(name: str) -> Callable:
    return METRIC_REGISTRY[name.lower().strip()]
