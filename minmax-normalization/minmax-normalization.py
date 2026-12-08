import numpy as np

def minmax_scale(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns a floating-point NumPy array matching the shape of X.
    """
    # Write code here
    arr = np.asarray(X, dtype=np.float64)
    arr_min = np.min(arr, axis=axis, keepdims=True)
    arr_max = np.max(arr, axis=axis, keepdims=True)
    ## safe denom
    denom = np.maximum(arr_max - arr_min, eps)

    return (arr - arr_min)/denom