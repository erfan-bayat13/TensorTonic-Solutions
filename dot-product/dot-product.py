import numpy as np

def dot_product(x: list, y: list) -> float:
    """
    Returns the dot product as a float.
    """
    # Write code here
    ## np.dot
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    return float(x @ y) ##np.inner