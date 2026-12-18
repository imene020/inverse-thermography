# inverse-thermography

Inferring the depth of a hidden defect from pulsed-thermography measurements, **with
uncertainty**, and choosing **which measurements to take**. It compares exact Bayesian
inference, a misspecified physics model, and neural posterior estimation (a conditional
generative model trained only on simulations), then uses expected information gain to
design the measurement schedule.

> **Data:** simulated from heat-conduction physics with known ground truth (CFRP plate,
> 4 mm, α = 4×10⁻⁷ m²/s). The forward model is shared with
> [thermography-defects](https://github.com/imene020/thermography-defects).

## The inverse problem
After a flash, the surface above a delamination at depth *d* stays warmer: in 1-D
conduction the contrast is C₁(t; d) = T(t; d)/T(t; L) − 1 (method of images). A real defect
has a finite radius *r*, so heat leaks around its edges and the late-time contrast is damped:
C(t; d, r) = C₁(t; d) · (1 − exp(−r²/4αt)). We observe C at a few times with noise
(σ = 0.02) and want p(d | y). The radius is unknown: a **nuisance parameter**.

## 1. Three ways to infer depth (400 test specimens, 12 log-spaced frames)

| Method | Depth RMSE | Mean posterior sd | 90% interval coverage | 50% coverage | Time per specimen |
|---|---|---|---|---|---|
| Bayes, 1-D physics only (ignores defect size) | 0.40 mm | 0.014 mm | **0.09** | 0.03 | 1.2 ms |
| Bayes, full model (radius marginalised on a grid) | **0.064 mm** | 0.039 mm | 0.86 | 0.48 | 3.2 ms |
| Neural posterior estimation (mixture density network) | 0.072 mm | 0.052 mm | **0.91** | 0.51 | **0.04 ms** |

- **Model misspecification is the dangerous failure.** Ignoring the defect size gives errors
  six times larger *and* very narrow posteriors: the 90% intervals contain the truth only 9%
  of the time.
- **Neural posterior estimation** learns q(d | y) from 60,000 simulations (10 s of training),
  never evaluating a likelihood. Its posterior means are within 0.012 mm of the exact ones on
  average, its intervals are well calibrated, and inference is ~80× faster than the grid:
  useful when every pixel of an image needs a posterior, or when the simulator has no
  tractable likelihood at all.

![Posteriors](results/posteriors.png)

## 2. Which frames should we record? (Bayesian experimental design)
Expected information gain EIG(S) = H[p(d)] − E[H[p(d | y_S)]] is estimated by Monte Carlo with
the exact posterior, and frames are added greedily from 60 candidate times (0.05–20 s).

| Budget | Log-uniform frames: RMSE / sd | Greedy EIG frames: RMSE / sd |
|---|---|---|
| 3 frames | 0.29 / 0.24 mm | **0.057 / 0.046 mm** |
| 5 frames | 0.090 / 0.064 mm | **0.057 / 0.035 mm** |
| 8 frames | 0.072 / 0.046 mm | **0.045 / 0.028 mm** |

With **3 well-chosen frames, depth is estimated better than with 12 log-spaced ones.** The
design concentrates on 3–11 s, where contrasts from the whole depth range separate most;
very early frames carry almost no information about depth for this prior.

![Designs](results/designs.png)

## Limitations and next steps
- Simulated 1-D physics with a simple lateral-leakage factor; real plates add anisotropy,
  uneven heating and multiple layers.
- The design is optimised on average over the prior (static). A sequential design, which
  picks the next frame after seeing the previous ones, and designs targeted at shallow
  defects are natural next steps.
- Replace the mixture density network with a conditional normalising flow or diffusion
  model, and infer depth, radius and material properties jointly for every pixel of a real
  thermogram.

## Reproducing the results

```bash
pip install -e . pytest
pytest -q
python run_all.py
```

`run_all.py` reproduces every number above in about 2 minutes on a CPU and writes `results/results.json` and the two figures.

## References
Cranmer, Brehmer & Louppe (2020), *The frontier of simulation-based inference* · Papamakarios
& Murray (2016), *Fast ε-free inference of simulation models with Bayesian conditional density
estimation* · Chaloner & Verdinelli (1995), *Bayesian experimental design: a review* ·
Rainforth et al. (2024), *Modern Bayesian experimental design* · Maldague (2001), *Theory and
practice of infrared technology for nondestructive testing*.
