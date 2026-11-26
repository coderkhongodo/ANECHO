"""Leave-echo-out multi-kernel evidence.

Evidence for a post is f(x) = sum_i a_i k(x, x_i) with a = (K + lam I)^-1 y (y = -1 real, +1 fake) and
k = c + sum_m w_m exp(-g_m (1 - cos_m)) + sum over pairs w_mn k_m k_n. For a kernel machine the prediction of a post when
its WHOLE echo group B is removed from training has a closed form, with G = (K + lam I)^-1:

    f_{-B}(x_B) = y_B - (G_BB)^-1 (G y)_B .

All weights, widths and the ridge are learned by minimising the logistic loss of these predictions: the training
objective is the risk on a story the model has never seen. Leave-one-out (every post its own group) would let the
other copies of a rumour vote for it.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def held_out(kernel: torch.Tensor, lam, y: torch.Tensor, same: torch.Tensor) -> torch.Tensor:
    """Closed-form predictions of every post without its group. ``same``: 1 where two posts share a group."""
    eye = torch.eye(len(y), device=y.device, dtype=y.dtype)
    inv = torch.cholesky_inverse(torch.linalg.cholesky(kernel + lam * eye))
    a = inv @ y
    block = torch.linalg.cholesky(inv * same + 1e-6 * eye)
    return y - torch.cholesky_solve(a[:, None], block)[:, 0]


class KernelEvidence:
    def __init__(self, views: Sequence[str], pairs: Sequence[Tuple[str, str]] = (), steps: int = 60, lr: float = 0.1,
                 learn: bool = True, const: float = 0.3):
        self.views, self.pairs, self.steps, self.lr, self.learn = list(views), list(pairs), steps, lr, learn
        self.const = const

    def _init(self, device):
        m, p = len(self.views), len(self.pairs)
        self.log_w = torch.zeros(m, device=device)
        self.log_g = torch.full((m,), float(np.log(2.0)), device=device)
        self.log_p = torch.full((p,), -2.0, device=device)
        self.log_lam = torch.tensor(float(np.log(0.3 * m)), device=device)
        self.cal = torch.zeros(2, device=device)
        self.params = [self.log_w, self.log_g, self.log_lam, self.cal] + ([self.log_p] if p else [])

    def kernel(self, cos: Dict[str, Tuple], j: int) -> torch.Tensor:
        ks = {v: torch.exp(-self.log_g[m].exp() * (1 - cos[v][j])) for m, v in enumerate(self.views)}
        k = self.const + sum(self.log_w[m].exp() * ks[v] for m, v in enumerate(self.views))
        for n, (a, b) in enumerate(self.pairs):
            k = k + self.log_p[n].exp() * ks[a] * ks[b]
        return k

    def fit(self, cos, y: np.ndarray, groups: np.ndarray, subset=None, log=None):
        """``subset``: positions used to learn the hyperparameters (all posts are used for the final solve)."""
        device = next(iter(cos.values()))[0].device
        self._init(device)
        s = torch.arange(len(y)) if subset is None else torch.as_tensor(subset)
        sub = {v: (c[0][s][:, s],) for v, c in cos.items()} if subset is not None else cos
        t = torch.tensor(2.0 * np.asarray(y) - 1, device=device, dtype=torch.float32)
        g = torch.as_tensor(np.unique(groups, return_inverse=True)[1], device=device)[s.to(device)]
        same, ts = (g[:, None] == g[None]).float(), t[s.to(device)]
        for p in self.params:
            p.requires_grad_(True)
        # Without learning, only the calibration is fitted.
        opt = torch.optim.Adam(self.params if self.learn else [self.cal], lr=self.lr)
        self.history: List[float] = []
        for step in range(self.steps):
            f = held_out(self.kernel(sub, 0), self.log_lam.exp() + 1e-3, ts, same)
            loss = F.softplus(-ts * (self.cal[0].exp() * f + self.cal[1])).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite leave-echo-out loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.history.append(float(loss.detach()))
            if log and step % 20 == 0:
                log(f"step {step:03d} held-out loss {self.history[-1]:.4f}")
        for p in self.params:
            p.requires_grad_(False)
        k = self.kernel(cos, 0)
        k.diagonal().add_(self.log_lam.exp() + 1e-3)
        self.alpha = torch.cholesky_solve(t[:, None], torch.linalg.cholesky(k))[:, 0]
        return self

    @torch.no_grad()
    def predict(self, cos, j: int) -> np.ndarray:
        """Calibrated log-odds of query set ``j`` (0 = the fitting posts themselves)."""
        return (self.cal[0].exp() * (self.kernel(cos, j) @ self.alpha) + self.cal[1]).cpu().numpy()

    def state(self) -> Dict[str, object]:
        """Everything learned: with the training posts' features this reproduces every prediction."""
        tensors = {k: getattr(self, k).detach().cpu() for k in ("log_w", "log_g", "log_p", "log_lam", "cal", "alpha")}
        return {"views": self.views, "pairs": self.pairs, "const": self.const, **tensors}

    def weights(self) -> Dict[str, float]:
        out = {v: float(self.log_w[m].exp()) for m, v in enumerate(self.views)}
        out.update({f"{a}*{b}": float(self.log_p[n].exp()) for n, (a, b) in enumerate(self.pairs)})
        return {**out, "ridge": float(self.log_lam.exp()) + 1e-3}
