import numpy as np


def sample_var_std(x: list) -> dict:
    """
    Fast vectorized sample variance and standard deviation using NumPy (ddof=1).
    """
    if len(x) < 2:
        raise ValueError("Input 'x' must have at least two elements for sample variance.")

    arr = np.asarray(x, dtype=np.float64)
    variance = float(np.var(arr, ddof=1))
    std_dev = float(np.std(arr, ddof=1))
    return {"variance": variance, "standard_deviation": std_dev}