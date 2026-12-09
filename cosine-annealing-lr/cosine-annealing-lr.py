import math


def cosine_annealing_schedule(
    base_lr: float, min_lr: float, total_steps: int, current_step: int
) -> float:
  """
    Returns the cosine-annealed learning rate for the requested step.
    """
  if total_steps <= 0:
    return float(min_lr)

  step = min(max(current_step, 0), total_steps)
  cosine_term = 1.0 + math.cos((math.pi * step) / total_steps)
  lr = min_lr + 0.5 * (base_lr - min_lr) * cosine_term
  return float(lr)