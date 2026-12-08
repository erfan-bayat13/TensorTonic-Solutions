import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    # Write code here
    feat = np.asarray(X, dtype=np.float64)
    n_samples = feat.shape[0]
    ## center the data
    mean = np.mean(feat,axis=0)
    centered = feat - mean
    ## cov
    cov = (centered.T @ centered) / (n_samples - 1)
    ## find eigenvalues
    eigvals, eigvecs = np.linalg.eigh(cov)
    top_idx = np.argsort(eigvals)[::-1][:k]
    top_vecs = eigvecs[:, top_idx]
    ## project the data
    projected = centered @ top_vecs
    return projected.tolist()