"""Week 2: evaluate a fixed policy from its model."""
import numpy as np

def evaluate_policy(p_pi, r_pi, gamma):
    """Return V solving V = r_pi + gamma * p_pi @ V as a 1D array."""
    p_pi = np.asarray(p_pi, dtype=float)
    r_pi = np.asarray(r_pi, dtype=float).reshape(-1)
    if p_pi.ndim != 2 or p_pi.shape[0] != p_pi.shape[1] or p_pi.shape[0] != r_pi.size:
        raise ValueError("P_pi must be [n,n], r_pi must be [n]")
    if not (0 <= gamma < 1):
        raise ValueError("This reference implementation requires 0 <= gamma < 1")
    system = np.eye(r_pi.size) - gamma * p_pi
    return np.linalg.solve(system, r_pi)
