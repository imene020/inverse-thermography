"""Reproduce every number in the README:  python run_all.py   (about 2 minutes on a CPU)"""
import json, os, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from invtherm.forward import T_GRID, simulate, contrast
from invtherm.bayes import GridPosterior, D_GRID
from invtherm.npe import NPE
from invtherm.design import greedy_design, log_uniform_design

os.makedirs("results", exist_ok=True)
NOISE, K = 0.02, 12
R = {}
idx = log_uniform_design(K); times = T_GRID[idx]
rng = np.random.default_rng(1)
d_te, r_te, y_full = simulate(400, rng, noise=NOISE)
y_te = y_full[:, idx]

def score(mean, lo90, hi90, lo50, hi50, sd, d):
    return dict(rmse_mm=round(float(np.sqrt(np.mean((mean - d) ** 2)) * 1e3), 3),
                mean_sd_mm=round(float(np.mean(sd)) * 1e3, 3),
                coverage90=round(float(np.mean((d >= lo90) & (d <= hi90))), 3),
                coverage50=round(float(np.mean((d >= lo50) & (d <= hi50))), 3))

out = {}
for name, lateral in [("Bayes, 1-D physics only (ignores defect size)", False), ("Bayes, full model (defect size marginalised)", True)]:
    gp = GridPosterior(times, NOISE, lateral=lateral)
    t0 = time.time(); s = gp.summary(y_te); dt = (time.time() - t0) / len(y_te)
    out[name] = score(s["mean"], s["q05"], s["q95"], s["q25"], s["q75"], s["sd"], d_te) | {"ms_per_specimen": round(dt * 1e3, 2)}
    if lateral: ref = s
rng2 = np.random.default_rng(2)
d_tr, r_tr, y_tr = simulate(60000, rng2, noise=NOISE)
t0 = time.time(); npe = NPE(K).fit(y_tr[:, idx], d_tr); train_s = time.time() - t0
t0 = time.time(); smp = npe.sample(y_te, 2000); dt = (time.time() - t0) / len(y_te)
q = lambda a: np.quantile(smp, a, axis=1)
out["Neural posterior estimation (amortised)"] = score(smp.mean(1), q(.05), q(.95), q(.25), q(.75), smp.std(1), d_te) | {"ms_per_specimen": round(dt * 1e3, 2), "training_s": round(train_s, 1)}
R["inference"] = out
R["npe_vs_exact_posterior_mean_gap_mm"] = round(float(np.mean(np.abs(smp.mean(1) - ref["mean"]))) * 1e3, 3)

# experimental design
gp_full = None
R["design"] = {}
designs = {}
for k in (3, 5, 8):
    g = greedy_design(k, noise=NOISE); u = log_uniform_design(k); designs[k] = g
    row = {}
    for nm, ix in [("log-uniform", u), ("greedy EIG", g)]:
        s = GridPosterior(T_GRID[ix], NOISE).summary(y_full[:, ix])
        row[nm] = dict(times_s=[round(float(T_GRID[i]), 2) for i in ix],
                       rmse_mm=round(float(np.sqrt(np.mean((s["mean"] - d_te) ** 2))) * 1e3, 3),
                       mean_sd_mm=round(float(np.mean(s["sd"])) * 1e3, 3))
    R["design"][f"K={k}"] = row
json.dump(R, open("results/results.json", "w"), indent=2)
print(json.dumps(R, indent=1))

# figures
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, j in zip(ax, [int(np.argmin(np.abs(d_te - 0.8e-3))), int(np.argmin(np.abs(d_te - 2.6e-3)))]):
    gp1 = GridPosterior(times, NOISE, lateral=False).summary(y_te[j:j+1])["post"][0]
    a.plot(D_GRID * 1e3, gp1 / gp1.max(), color="#dc2626", label="1-D physics only")
    a.plot(D_GRID * 1e3, ref["post"][j] / ref["post"][j].max(), color="#111827", label="full model (exact)")
    h, e = np.histogram(smp[j] * 1e3, bins=50, range=(d_te[j]*1e3-0.35, d_te[j]*1e3+0.35))
    a.step(e[:-1], h / h.max(), where="post", color="#2563eb", label="neural posterior")
    a.axvline(d_te[j] * 1e3, ls="--", color="#16a34a", label="true depth")
    a.set_xlabel("defect depth (mm)"); a.set_yticks([]); a.set_title(f"true depth {d_te[j]*1e3:.2f} mm, defect radius {r_te[j]*1e3:.1f} mm"); a.set_xlim(d_te[j]*1e3-0.35, d_te[j]*1e3+0.35)
ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig("results/posteriors.png", dpi=130)
plt.figure(figsize=(7, 2.6))
for row, k in enumerate((3, 5, 8)):
    plt.scatter(T_GRID[designs[k]], [row] * k, color="#2563eb", s=30)
    plt.scatter(T_GRID[log_uniform_design(k)], [row + 0.25] * k, color="#94a3b8", s=18)
plt.xscale("log"); plt.yticks([0, 1, 2], ["K=3", "K=5", "K=8"]); plt.xlabel("measurement time (s)  ·  blue: greedy EIG, grey: log-uniform")
plt.tight_layout(); plt.savefig("results/designs.png", dpi=130)
