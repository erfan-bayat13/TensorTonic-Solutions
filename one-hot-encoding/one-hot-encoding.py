import numpy as np


def one_hot(y: list, num_classes=None) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, K).
    """
    arr = np.asarray(y, dtype=np.intp)
    n = arr.size
    if num_classes is None:
        num_classes = int(arr.max()) + 1 if n > 0 else 0

    if num_classes <= 256:
        return np.eye(num_classes, dtype=np.float64)[arr]

    out = np.zeros((n, num_classes), dtype=np.float64)
    if n > 0:
        out.ravel()[np.arange(0, n * num_classes, num_classes, dtype=np.intp) + arr] = 1.0
    return out