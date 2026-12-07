import numpy as np


def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    A = np.asarray(matrix, dtype=np.float64)

    # Fast path: symmetric matrices use LAPACK's dsyevd (2-5x faster, already sorted & real)
    if np.array_equal(A, A.T):
        return np.linalg.eigvalsh(A)

    # General real matrix path: strip tiny imaginary noise and sort
    return np.sort(np.linalg.eigvals(A).real)