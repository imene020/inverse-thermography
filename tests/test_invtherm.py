import numpy as np
from invtherm.forward import contrast, simulate, T_GRID
from invtherm.bayes import GridPosterior
from invtherm.npe import NPE
from invtherm.design import greedy_design, log_uniform_design, expected_entropy


def test_deeper_defects_appear_later_and_weaker():
    c = contrast(T_GRID, [0.6e-3, 2.0e-3])
    t_half = [T_GRID[np.argmax(ci >= 0.5 * ci.max())] for ci in c]
    assert t_half[0] < t_half[1]
    assert c[0, 30] > c[1, 30]


def test_lateral_leakage_only_reduces_contrast():
    c1 = contrast(T_GRID, 1.5e-3)
    c2 = contrast(T_GRID, 1.5e-3, 3e-3)
    assert np.all(c2 <= c1 + 1e-12) and c2[-1] < c1[-1]


def test_grid_posterior_is_calibrated():
    rng = np.random.default_rng(0)
    idx = log_uniform_design(10)
    d, r, y = simulate(80, rng, noise=0.02)
    s = GridPosterior(T_GRID[idx], 0.02).summary(y[:, idx])
    cov = np.mean((d >= s["q05"]) & (d <= s["q95"]))
    assert 0.78 <= cov <= 0.98


def test_ignoring_defect_size_is_overconfident():
    rng = np.random.default_rng(1)
    idx = log_uniform_design(10)
    d, r, y = simulate(80, rng, noise=0.02)
    s = GridPosterior(T_GRID[idx], 0.02, lateral=False).summary(y[:, idx])
    assert np.mean((d >= s["q05"]) & (d <= s["q95"])) < 0.5


def test_npe_learns_depth():
    rng = np.random.default_rng(2)
    idx = log_uniform_design(8)
    d, r, y = simulate(6000, rng, noise=0.02)
    npe = NPE(8).fit(y[:, idx], d, epochs=8)
    dt, rt, yt = simulate(100, np.random.default_rng(3), noise=0.02)
    est = npe.sample(yt[:, idx], 400).mean(1)
    assert np.sqrt(np.mean((est - dt) ** 2)) < 0.25e-3


def test_greedy_design_beats_uniform_in_expected_entropy():
    from invtherm.design import _table
    from invtherm.bayes import D_GRID, R_GRID
    rng = np.random.default_rng(4)
    tab = _table()
    di, ri = rng.integers(0, len(D_GRID), 150), rng.integers(0, len(R_GRID), 150)
    eps = rng.normal(0, 0.02, (150, 3))
    g = greedy_design(3, noise=0.02, m=150, seed=4)
    assert expected_entropy(g, tab, di, ri, eps, 0.02) < expected_entropy(log_uniform_design(3), tab, di, ri, eps, 0.02)
