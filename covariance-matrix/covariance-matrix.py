import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    # Write code here
    M = np.asarray(X, dtype=np.float64)
    mean = np.mean(X)
    n_samples = M.shape[0]
    mean = np.mean(M, axis=0)
    centered = M - mean
    cov = (centered.T @ centered) / (n_samples - 1)
    return cov