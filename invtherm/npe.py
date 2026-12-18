"""Neural posterior estimation: a conditional generative model q(d | y).

A mixture density network (PyTorch) is trained only on simulations (d, r, y) drawn
from the prior. It never needs the likelihood, so it also works for simulators whose
likelihood is intractable (the setting of simulation-based inference). Once trained,
inference for a new measurement is a single forward pass ("amortised").
"""
import numpy as np
import torch
from torch import nn

D_LO, D_HI = 0.4e-3, 3.2e-3


class MDN(nn.Module):
    def __init__(self, n_in, k=4, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 3 * k))
        self.k = k

    def forward(self, x):
        o = self.net(x)
        logit, mu, logs = o[:, :self.k], o[:, self.k:2 * self.k], o[:, 2 * self.k:]
        return torch.log_softmax(logit, -1), mu, logs.clamp(-6, 2)


class NPE:
    def __init__(self, n_in, seed=0):
        torch.manual_seed(seed)
        self.m = MDN(n_in)

    def _x(self, y):
        return torch.tensor((np.asarray(y) - self.mu) / self.sd, dtype=torch.float32)

    @staticmethod
    def _z(d):  # map depth to an unbounded scale
        u = (np.asarray(d) - D_LO) / (D_HI - D_LO)
        u = np.clip(u, 1e-4, 1 - 1e-4)
        return np.log(u / (1 - u))

    @staticmethod
    def _d(z):
        return D_LO + (D_HI - D_LO) / (1 + np.exp(-z))

    def fit(self, y, d, epochs=40, lr=2e-3, batch=512):
        self.mu, self.sd = y.mean(0), y.std(0) + 1e-6
        x, z = self._x(y), torch.tensor(self._z(d), dtype=torch.float32)
        opt = torch.optim.Adam(self.m.parameters(), lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            for b in torch.randperm(len(x)).split(batch):
                lw, mu, ls = self.m(x[b])
                lp = lw - 0.5 * ((z[b, None] - mu) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)
                loss = -torch.logsumexp(lp, -1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        return self

    @torch.no_grad()
    def sample(self, y, n=2000, seed=0):
        g = torch.Generator().manual_seed(seed)
        lw, mu, ls = self.m(self._x(y))
        comp = torch.multinomial(lw.exp(), n, replacement=True, generator=g)
        z = torch.gather(mu, 1, comp) + torch.gather(ls.exp(), 1, comp) * torch.randn(comp.shape, generator=g)
        return self._d(z.numpy())   # (n_obs, n) depth samples in metres
