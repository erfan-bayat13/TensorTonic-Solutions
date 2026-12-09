import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    # Write code here
    g = np.asarray(g,dtype=np.float64)
    L2 = np.linalg.norm(g) 
    if L2 > max_norm:
        g_clipped = g * max_norm / L2
    else:
        g_clipped = g
    return g_clipped