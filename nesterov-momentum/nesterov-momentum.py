import numpy as np


def nesterov_momentum_step(
    w: list, v: list, grad: list, lr: float = 0.01, momentum: float = 0.9
) -> dict:
  """
    Returns a dictionary with new_w and new_v.
    """
  w = np.asarray(w, dtype=float)
  v = np.asarray(v, dtype=float)
  grad = np.asarray(grad, dtype=float)

  # Update velocity using the lookahead gradient
  v_new = momentum * v + lr * grad

  # Update weights
  w_new = w - v_new

  return {"new_w": w_new.tolist(), "new_v": v_new.tolist()}