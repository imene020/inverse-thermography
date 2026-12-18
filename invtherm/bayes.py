"""Exact Bayesian inference on a grid (the reference) and a misspecified variant."""
import numpy as np
from .forward import contrast

D_GRID = np.linspace(0.4e-3, 3.2e-3, 141)
R_GRID = np.linspace(2e-3, 10e-3, 81)


class GridPosterior:
    """p(d | y) ∝ Σ_r p(y | d, r) p(d) p(r), uniform priors, Gaussian noise.

    With `lateral=False` the model ignores the defect radius (pure 1-D physics),
    which is what a simple calibration curve implicitly assumes.
    """
    def __init__(self, times, noise=0.01, lateral=True):
        self.times, self.noise, self.lateral = np.asarray(times), noise, lateral
        if lateral:
            self.table = contrast(self.times, D_GRID[:, None], R_GRID[None, :])   # (nd, nr, nt)
        else:
            self.table = contrast(self.times, D_GRID)[:, None, :]                 # (nd, 1, nt)

    def log_post(self, y):
        """y: (n, nt) -> normalised log posterior over D_GRID, shape (n, nd)."""
        y = np.atleast_2d(y)
        diff = y[:, None, None, :] - self.table[None]
        ll = -0.5 * (diff ** 2).sum(-1) / self.noise ** 2           # (n, nd, nr)
        m = ll.max(axis=(1, 2), keepdims=True)
        with np.errstate(divide="ignore"):
            lp = np.log(np.exp(ll - m).mean(-1)) + m[..., 0]           # marginalise r
        lp -= lp.max(1, keepdims=True)
        lp -= np.log(np.exp(lp).sum(1, keepdims=True))
        return lp

    def _refined(self, y1, p_coarse):
        """Second pass on a fine local grid around the coarse posterior mass.
        Shallow defects give posteriors narrower than the coarse grid spacing."""
        cdf = np.cumsum(p_coarse)
        lo = D_GRID[max((cdf < 1e-4).sum() - 2, 0)]
        hi = D_GRID[min((cdf < 1 - 1e-4).sum() + 2, len(D_GRID) - 1)]
        dg = np.linspace(lo, hi, 241)
        rg = R_GRID if self.lateral else None
        tab = contrast(self.times, dg[:, None], rg[None, :]) if self.lateral else contrast(self.times, dg)[:, None, :]
        ll = -0.5 * ((y1 - tab) ** 2).sum(-1) / self.noise ** 2
        m = ll.max()
        lp = np.log(np.exp(ll - m).mean(-1) + 1e-300)
        p = np.exp(lp - lp.max()); p /= p.sum()
        return dg, p

    def summary(self, y, refine=True):
        y = np.atleast_2d(y)
        p = np.exp(self.log_post(y))
        keys = ["mean", "sd", "q05", "q25", "q75", "q95"]
        out = {k: np.empty(len(y)) for k in keys}
        for i in range(len(y)):
            dg, pi = self._refined(y[i], p[i]) if refine else (D_GRID, p[i])
            mean = pi @ dg
            cdf = np.cumsum(pi)
            out["mean"][i] = mean
            out["sd"][i] = np.sqrt(max(pi @ dg ** 2 - mean ** 2, 0))
            for k, a in [("q05", .05), ("q25", .25), ("q75", .75), ("q95", .95)]:
                out[k][i] = np.interp(a, cdf, dg)
        out["post"] = p
        return out
