import numpy as np


def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n == 0:
        raise ValueError("Input 'x' must not be empty.")
    if not (0.0 < ci < 1.0):
        raise ValueError("Confidence level 'ci' must be strictly between 0 and 1.")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    samples = arr[idx]

    boot_means = np.mean(samples, axis=1)
    alpha = 1.0 - ci
    lower, upper = np.percentile(boot_means, [(alpha / 2.0) * 100.0, (1.0 - alpha / 2.0) * 100.0])

    return {
        "bootstrap_mean": float(np.mean(boot_means)),
        "lower": float(lower),
        "upper": float(upper),
    }