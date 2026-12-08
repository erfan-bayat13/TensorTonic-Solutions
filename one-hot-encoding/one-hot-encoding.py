import numpy as np


def one_hot(y: list, num_classes=None) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, K).
    """
    arr = np.asarray(y, dtype=np.int64).ravel()
    n = arr.size

    if num_classes is None:
        if n == 0:
            raise ValueError("Cannot infer num_classes from an empty input 'y'.")
        k = int(np.max(arr)) + 1
    else:
        k = int(num_classes)

    if k < 0:
        raise ValueError("num_classes must be non-negative.")
    if n > 0 and (np.any(arr < 0) or np.any(arr >= k)):
        raise ValueError("Class labels in 'y' must be in [0, num_classes - 1].")

    out = np.zeros((n, k), dtype=np.float64)
    if n > 0:
        out[np.arange(n), arr] = 1.0

    return out