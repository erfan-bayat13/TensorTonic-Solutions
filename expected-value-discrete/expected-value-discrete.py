import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    ### this is the numpy version with Zero intermediate array and Direct list ingestion
    return float(np.dot(x, p))