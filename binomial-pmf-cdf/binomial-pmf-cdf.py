def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Faster O(min(k, n)) implementation using recurrence instead of repeated comb() and pow().
    """
    if k < 0:
        return {"pmf": 0.0, "cdf": 0.0}
    if p == 0.0:
        pmf = 1.0 if k == 0 else 0.0
        return {"pmf": pmf, "cdf": 1.0}
    if p == 1.0:
        pmf = 1.0 if k == n else 0.0
        cdf = 1.0 if k >= n else 0.0
        return {"pmf": pmf, "cdf": cdf}

    upper = min(k, n)
    term = (1.0 - p) ** n
    cdf = term
    pmf = term if k == 0 else 0.0

    ratio_factor = p / (1.0 - p)
    for i in range(upper):
        term = term * ((n - i) / (i + 1)) * ratio_factor
        cdf += term
        if i + 1 == k:
            pmf = term

    return {"pmf": pmf, "cdf": cdf}