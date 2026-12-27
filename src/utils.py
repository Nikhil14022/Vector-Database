import numpy as np
import random
import os

def normalize_vector(v: np.ndarray) -> np.ndarray:
    """
    L2 Normalizes a vector or batch of vectors to unit length.
    v -> v / ||v||
    
    Args:
        v: Input vector (D,) or batch (N, D)
        
    Returns:
        Normalized vector(s).
    """
    v = np.asarray(v)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    # Avoid division by zero
    norm = np.maximum(norm, 1e-12)
    return v / norm

def set_seed(seed: int = 42) -> None:
    """
    Sets the random seed for Python, NumPy, and environment to ensure determinism.
    
    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def make_contiguous(v: np.ndarray, dtype=np.float32) -> np.ndarray:
    """
    Ensures the array is C-contiguous in memory for optimized access.
    Useful before passing to heavy compute functions.
    """
    return np.ascontiguousarray(v, dtype=dtype)
