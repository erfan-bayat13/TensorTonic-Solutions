import math
import numpy as np


def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = arr.shape[0]
    if n < 2:
        raise ValueError("Input 'x' must contain at least 2 observations.")

    mean = float(np.mean(arr))
    centered = arr - mean
    std = math.sqrt(float(np.dot(centered, centered)) / (n - 1))

    diff = mean - mu0
    if std == 0.0:
        if diff == 0.0:
            return 0.0
        return math.copysign(math.inf, diff)

    return float(diff / (std / math.sqrt(n)))