import numpy as np

def batch_generator(X: list, y: list, batch_size: int, seed: int = 42, drop_last: bool = False):
    """
    Returns a generator of (X_batch, y_batch) tuples.
    """
    # Write code here
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y)
    n_samples = X_arr.shape[0]
    if y_arr.shape[0] != n_samples:
        raise ValueError("X and y must have the same number of samples.")

    rng = np.random.default_rng(seed) 
    indices = rng.permutation(n_samples)
    for start in range(0, n_samples, batch_size):
        end = start + batch_size
        if end > n_samples:
            if drop_last:
                break
            end = n_samples

        batch_idx = indices[start:end]
        yield X_arr[batch_idx], y_arr[batch_idx]
    