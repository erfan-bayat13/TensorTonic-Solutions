import numpy as np


def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    """
    Returns a list of dictionaries with train_idx and val_idx.
    """
    if N <= 0:
        raise ValueError("N must be a positive integer.")
    if k < 2 or k > N:
        raise ValueError("k must be at least 2 and at most N.")

    indices = np.arange(N)

    if shuffle:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(indices)

    folds = np.array_split(indices, k)
    splits = []

    for i in range(k):
        val_idx = folds[i]

        # Collect all remaining folds before concatenating
        remaining = [folds[j] for j in range(k) if j != i]
        train_idx = np.concatenate(remaining)

        splits.append({
            "train_idx": train_idx,
            "val_idx": val_idx,
        })

    return splits