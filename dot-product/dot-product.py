import numpy as np

def dot_product(x: list, y: list) -> float:
    """
    Returns the dot product as a float.
    """
    # Write code here
    tot = 0
    for i in range(len(x)):
        tot = tot + x[i] * y[i]
    return tot