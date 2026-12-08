import numpy as np


def impute_missing(X: list, strategy: str = "mean") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as X.
    """
    arr = np.array(X, dtype=np.float64, copy=True)
    mask = np.isnan(arr)

    if not mask.any():
        return arr

    if strategy == "mean":
        counts = arr.shape[0] - mask.sum(axis=0)
        sums = np.nansum(arr, axis=0)
        fill = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    elif strategy == "median":
        fill = np.nanmedian(arr, axis=0)
        fill = np.nan_to_num(fill, nan=0.0)
    else:
        raise ValueError(f"Unsupported strategy: {strategy!r}. Expected 'mean' or 'median'.")

    if arr.ndim == 1:
        arr[mask] = fill
    else:
        rows, cols = np.nonzero(mask)
        arr[rows, cols] = fill[cols]

    return arr