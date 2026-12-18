"""Bayesian experimental design: which measurement times tell us most about depth?

Expected information gain  EIG(S) = H[p(d)] - E_{d,r,y_S}[ H[p(d | y_S)] ],
estimated by Monte Carlo with the exact grid posterior. Times are chosen greedily
from the candidate grid under a fixed budget of K frames.
"""
import numpy as np
from .bayes import D_GRID, R_GRID
from .forward import contrast, T_GRID


def _table():
    return contrast(T_GRID, D_GRID[:, None], R_GRID[None, :])   # (nd, nr, nt)


def expected_entropy(idx, table, d_i, r_i, eps, noise):
    """Average posterior entropy of d when measuring at time indices `idx`."""
    tab = table[:, :, idx]                                  # (nd, nr, k)
    y = table[d_i, r_i][:, idx] + eps[:, :len(idx)]         # (m, k)
    diff = y[:, None, None, :] - tab[None]
    ll = -0.5 * (diff ** 2).sum(-1) / noise ** 2
    m = ll.max(axis=(1, 2), keepdims=True)
    with np.errstate(divide="ignore"):
        lp = np.log(np.exp(ll - m).mean(-1)) + m[..., 0]
    lp -= lp.max(1, keepdims=True)
    p = np.exp(lp); p /= p.sum(1, keepdims=True)
    return float(-(p * np.log(p + 1e-300)).sum(1).mean())


def greedy_design(K, noise=0.01, m=300, seed=0):
    rng = np.random.default_rng(seed)
    table = _table()
    d_i, r_i = rng.integers(0, len(D_GRID), m), rng.integers(0, len(R_GRID), m)
    eps = rng.normal(0, noise, (m, K))
    chosen = []
    for _ in range(K):
        best = min((i for i in range(len(T_GRID)) if i not in chosen),
                   key=lambda i: expected_entropy(chosen + [i], table, d_i, r_i, eps, noise))
        chosen.append(best)
    return sorted(chosen)


def log_uniform_design(K):
    return list(np.round(np.linspace(0, len(T_GRID) - 1, K)).astype(int))
