import numpy as np


def streaming_minmax(D: int, batches: list, eps: float = 1e-8) -> dict:
    """
    Returns a dictionary with normalized_batches, min, and max.
    """
    running_min = np.full(D, np.inf, dtype=np.float64)
    running_max = np.full(D, -np.inf, dtype=np.float64)
    normalized_batches = []
    seen_data = False

    for b in batches:
        arr = np.asarray(b, dtype=np.float64)
        if arr.size == 0:
            normalized_batches.append(arr.reshape(0, D))
            continue
        if arr.ndim == 1:
            arr = arr.reshape(-1, D)

        seen_data = True
        running_min = np.minimum(running_min, np.min(arr, axis=0))
        running_max = np.maximum(running_max, np.max(arr, axis=0))

        denom = np.maximum(running_max - running_min, eps)
        normalized_batches.append((arr - running_min) / denom)

    if not seen_data:
        running_min = np.zeros(D, dtype=np.float64)
        running_max = np.zeros(D, dtype=np.float64)

    return {
        "normalized_batches": normalized_batches,
        "min": running_min,
        "max": running_max,
    }