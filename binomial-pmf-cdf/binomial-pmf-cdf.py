import math


def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    if k < 0:
        return {"pmf": 0.0, "cdf": 0.0}

    upper = min(k, n)
    cdf = 0.0
    for i in range(upper + 1):
        cdf += math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))

    pmf = math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k)) if k <= n else 0.0

    return {"pmf": pmf, "cdf": cdf}