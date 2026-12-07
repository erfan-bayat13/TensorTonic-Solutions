import numpy as np


def pearson_correlation(X: list) -> np.ndarray:
    """
    Computes the (D, D) Pearson correlation matrix directly from L2-normalized
    mean-centered columns without building the covariance matrix first.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("X must be a 2D array with at least 2 samples.")

    # 1. Center each column (feature) across samples
    centered = arr - np.mean(arr, axis=0)

    # 2. Compute L2 norm of each centered column -> shape (D,)
    norms = np.linalg.norm(centered, axis=0)

    # 3. Normalize non-zero-norm columns; leave zero-variance columns as NaN
    valid = norms > 0.0
    normed = np.full_like(centered, np.nan)
    normed[:, valid] = centered[:, valid] / norms[valid]

    # 4. Pairwise dot products of normalized columns -> shape (D, D)
    with np.errstate(invalid="ignore"):
        corr = normed.T @ normed

    return corr