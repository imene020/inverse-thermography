"""Forward model: thermal contrast above a subsurface defect after a flash.

1-D conduction (method of images) gives the surface temperature of a plate of
thickness L:  T(t; L) ∝ (1/√t) [1 + 2 Σ_n exp(-n² L² / (α t))].
Above a delamination at depth d the material behaves like a plate of thickness d,
so the 1-D contrast is  C1(t; d) = T(t; d) / T(t; L) - 1.
A real defect has a finite radius r: heat leaks around its edges, which damps the
contrast at late times. We model this with the lateral factor
g(t; r) = 1 - exp(-r² / (4 α t)), so  C(t; d, r) = C1(t; d) · g(t; r).
The radius r is a nuisance parameter: unknown, but it changes the signal.
"""
import numpy as np

ALPHA = 4e-7     # thermal diffusivity of CFRP through the thickness, m²/s
PLATE = 4e-3     # plate thickness, m
T_GRID = np.geomspace(0.05, 20.0, 60)   # candidate measurement times, s


def surface_T(t, L, n_terms=40):
    """t: times (..., nt); L broadcastable against t. Returns shape broadcast(t, L)."""
    t = np.asarray(t, float)
    L = np.asarray(L, float)
    n = np.arange(1, n_terms + 1)
    s = np.exp(-(n ** 2) * (L[..., None] ** 2) / (ALPHA * t[..., None])).sum(-1)
    return (1 + 2 * s) / np.sqrt(np.pi * t)


def contrast(t, d, r=None):
    """d, r in metres (scalars or broadcastable arrays); returns contrast at times t."""
    t = np.asarray(t, float)
    d = np.asarray(d, float)[..., None]
    c1 = surface_T(t, d) / surface_T(t, PLATE) - 1.0
    if r is None:
        return c1
    r = np.asarray(r, float)[..., None]
    return c1 * (1 - np.exp(-(r ** 2) / (4 * ALPHA * t)))


def simulate(n, rng, times=T_GRID, noise=0.01, d_range=(0.4e-3, 3.2e-3), r_range=(2e-3, 10e-3)):
    """Draw (d, r) from the prior and return noisy contrast curves."""
    d = rng.uniform(*d_range, n)
    r = rng.uniform(*r_range, n)
    y = contrast(times, d, r) + rng.normal(0, noise, (n, len(times)))
    return d, r, y
