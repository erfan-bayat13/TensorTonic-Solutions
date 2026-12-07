import numpy as np


def sample_var_std(x: list) -> dict:
    """
    Single-pass vectorized sample variance and std using centered dot product.
    """
    n = len(x)
    if n < 2:
        raise ValueError("Input 'x' must have at least two elements for sample variance.")

    arr = np.asarray(x, dtype=np.float64)
    diff = arr - np.mean(arr)
    variance = float(np.dot(diff, diff) / (n - 1))
    std_dev = float(np.sqrt(variance))
    return {"variance": variance, "standard_deviation": std_dev}