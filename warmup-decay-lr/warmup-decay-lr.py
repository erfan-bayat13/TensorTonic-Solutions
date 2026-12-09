def warmup_decay_schedule(
    base_lr: float, warmup_steps: int, total_steps: int, current_step: int
) -> float:
  """
    Returns the learning rate for the requested training step.
    """
  if warmup_steps > 0 and current_step < warmup_steps:
    return float(base_lr * (current_step / warmup_steps))

  decay_steps = total_steps - warmup_steps
  if decay_steps <= 0:
    return float(base_lr)

  remaining = max(0, total_steps - current_step)
  return float(base_lr * (remaining / decay_steps))