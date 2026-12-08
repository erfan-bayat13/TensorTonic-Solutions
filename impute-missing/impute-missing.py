import numpy as np

def impute_missing(X: list, strategy: str = "mean") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as X.
    """
    # Write code here
    arr = np.asarray(X, dtype=np.float64)
    mask = np.isnan(arr)

    if not np.any(mask):
        return arr.copy()

    if strategy == "mean":
        fill = np.nanmean(arr, axis=0, keepdims=True)
    elif strategy == "median":
        fill = np.nanmedian(arr, axis=0, keepdims=True)
    else:
        raise ValueError(f"Unsupported strategy: {strategy!r}. Expected 'mean' or 'median'.")

    fill = np.nan_to_num(fill, nan=0.0)
    return np.where(mask, fill, arr)