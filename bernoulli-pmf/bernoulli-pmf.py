import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    # Write code here
    if not (0.0 <= p <= 1.0):
        raise ValueError("Probability 'p' must be between 0.0 and 1.0.")

    arr = np.asarray(x)
    pmf = np.where(arr == 1, p, 1.0 - p).tolist()

    return {
        "pmf": pmf,
        "mean": float(p),
        "variance": float(p * (1.0 - p)),
    }