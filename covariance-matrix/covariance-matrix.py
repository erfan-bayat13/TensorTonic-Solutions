import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    # Write code here
    M = np.asarray(X, dtype=np.float64)
    mean = np.mean(X)

    if M.ndim != 2:
        raise ValueError("Input 'X' must be a 2D array of shape (n_samples, n_features).")

    n_samples = M.shape[0]
    if n_samples < 2:
        raise ValueError("At least 2 samples are required to compute sample covariance.")

    mean = np.mean(M, axis=0)
    centered = M - mean
    cov = (centered.T @ centered) / (n_samples - 1)
    return cov