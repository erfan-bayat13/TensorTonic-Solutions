import math

def poisson_pmf_cdf(lam: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    # Write code here
    if k < 0:
        return {"pmf": 0.0, "cdf": 0.0}
    exp_neg_lam = math.exp(-lam)
    pmf = (lam ** k) * exp_neg_lam / math.factorial(k)
    cdf = 0.0
    for i in range(k + 1):
        cdf += (lam ** i) * exp_neg_lam / math.factorial(i)

    return {"pmf": pmf, "cdf": cdf}