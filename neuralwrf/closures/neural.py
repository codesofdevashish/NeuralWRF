"""Learned subgrid closure.

The network maps local, dimensionless, rotation- and Galilean-invariant scalars
to four bounded coefficients of the flux-form mixed closure in ``mixing.py``.
What is guaranteed by construction, not by a loss term:

* conservation of mass, momentum, heat and scalars (fluxes, closed lids);
* Km, Kh >= 0; tensor coefficients in [c_min, c_max] and allowed to be negative, because at coarse
  resolution the closure must also be able to offset the upwind scheme's own dissipation;
* symmetry under horizontal reflection and x-y exchange (invariant inputs, symmetric box filter);
* no access to, and no way to alter, pressure gradient, Coriolis or continuity terms.

What is *not* guaranteed: skill outside the training envelope. ``envelope``
stores the training range of each input and ``out_of_range`` reports the
fraction of cells beyond it, which the run monitor logs.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .. import operators as op
from ..constants import G, THETA_REF
from ..operators import X, Y
from .conventional import Closure
from .mixing import Coefficients, mixing_tendencies, resolved_gradients, strain_invariants

FEATURES = ("strain_frac", "vort_frac", "strat_frac", "horiz_buoy_frac", "log_rate",
            "strain_contrast", "vort_contrast", "rate_contrast", "floor_proximity", "lid_proximity")


def box_mean(f, g):
    """Symmetric 1-2-1 filter in every active direction; reflecting lids."""
    f = 0.25 * (f.roll(1, X) + 2 * f + f.roll(-1, X))
    if not g.is_2d:
        f = 0.25 * (f.roll(1, Y) + 2 * f + f.roll(-1, Y))
    p = torch.cat([f[:, :1], f, f[:, -1:]], 1)
    return 0.25 * (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:])


def closure_features(pr, g, base):
    thm = pr["thm_p"] + base.theta_m
    grad, gth = resolved_gradients(pr, g, thm)
    S2, W2 = strain_invariants(grad)
    b = G / THETA_REF
    N2, M2 = b * gth[2], b * torch.sqrt(gth[0] ** 2 + gth[1] ** 2 + 1e-20)
    tot = S2 + W2 + N2.abs() + M2 + 1e-8                       # [s-2]
    S2b, W2b, totb = box_mean(S2, g), box_mean(W2, g), box_mean(tot, g)
    zc = torch.as_tensor(g.zc, dtype=S2.dtype, device=S2.device).reshape(-1, 1, 1)
    ztop = float(g.zf[-1])
    one = torch.ones_like(S2)
    feats = [S2 / tot, W2 / tot, N2 / tot, M2 / tot, 0.25 * torch.log(tot / 1e-4),
             (S2 - S2b) / (S2 + S2b + 1e-8), (W2 - W2b) / (W2 + W2b + 1e-8), (tot - totb) / (tot + totb),
             torch.exp(-zc / g.delta) * one, torch.exp(-(ztop - zc) / g.delta) * one]
    return torch.stack(feats, -1), S2, grad, gth


class NeuralMixedClosure(nn.Module, Closure):
    module_id = "turbulence.neural_mixed"

    def __init__(self, width: int = 32, depth: int = 2, background_K: float = 0.0,
                 cs2_max: float = 0.10, c_min: float = -0.25, c_max: float = 0.5):
        super().__init__()
        n = len(FEATURES)
        layers, d = [], n
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        head = nn.Linear(d, 4)
        nn.init.zeros_(head.weight)
        # start next to "no closure": Cs^2 ~ 0.002, tensor coefficients exactly zero
        zero = float(torch.logit(torch.tensor(-c_min / (c_max - c_min))))
        head.bias.data = torch.tensor([-4.0, -4.0, zero, zero])
        self.net = nn.Sequential(*layers, head)
        self.hyper = dict(width=width, depth=depth, background_K=background_K, cs2_max=cs2_max, c_min=c_min, c_max=c_max)
        self.bg, self.cs2_max, self.c_min, self.c_max = background_K, cs2_max, c_min, c_max
        self.register_buffer("lo", torch.full((n,), -float("inf")))
        self.register_buffer("hi", torch.full((n,), float("inf")))
        self.out_of_range = None

    @property
    def n_parameters(self):
        return sum(p.numel() for p in self.net.parameters())

    def set_envelope(self, lo, hi):
        self.lo.copy_(lo)
        self.hi.copy_(hi)

    def coefficients(self, pr, g, base, _keep=None):
        x, S2, grad, gth = closure_features(pr, g, base)
        with torch.no_grad():
            self.out_of_range = ((x < self.lo) | (x > self.hi)).any(-1).float().mean()
        a = torch.sigmoid(self.net(x))
        rate = torch.sqrt(S2 + 1e-12)
        Km = self.cs2_max * a[..., 0] * g.delta ** 2 * rate + self.bg
        Kh = 3 * self.cs2_max * a[..., 1] * g.delta ** 2 * rate + self.bg
        if _keep is not None:
            _keep["grads"] = (grad, gth)
        span = self.c_max - self.c_min
        return Coefficients(Km, Kh, self.c_min + span * a[..., 2], self.c_min + span * a[..., 3])

    def forward(self, pr, g, base):
        return mixing_tendencies(pr, self.coefficients(pr, g, base), g, base)

    def save(self, path, meta=None):
        torch.save({"hyper": self.hyper, "state": self.state_dict(), "meta": meta or {}}, path)

    @classmethod
    def load(cls, weights="v1", **override):
        """``weights``: a file path or the name of a shipped set ("v1", see docs/CLOSURE_CARD.md)."""
        shipped = Path(__file__).parent / "weights" / f"neural_mixed_{weights}.pt"
        path = shipped if shipped.is_file() else Path(weights)
        blob = torch.load(path, map_location="cpu", weights_only=True)
        m = cls(**{**blob["hyper"], **override})
        m.load_state_dict(blob["state"])
        m.meta = blob["meta"]
        return m


class TunedMixedClosure(nn.Module, Closure):
    """Same flux form with four global constants: the ablation that isolates what the network adds."""
    module_id = "turbulence.tuned_mixed"

    def __init__(self, background_K: float = 0.0, cs2_max: float = 0.10, c_min: float = -0.25, c_max: float = 0.5):
        super().__init__()
        zero = float(torch.logit(torch.tensor(-c_min / (c_max - c_min))))
        self.raw = nn.Parameter(torch.tensor([-4.0, -4.0, zero, zero]))
        self.bg, self.cs2_max, self.c_min, self.c_max = background_K, cs2_max, c_min, c_max

    def coefficients(self, pr, g, base):
        thm = pr["thm_p"] + base.theta_m
        grad, _ = resolved_gradients(pr, g, thm)
        S2, _ = strain_invariants(grad)
        a = torch.sigmoid(self.raw)
        k = self.cs2_max * g.delta ** 2 * torch.sqrt(S2 + 1e-12)
        one = torch.ones_like(S2)
        span = self.c_max - self.c_min
        return Coefficients(a[0] * k + self.bg, 3 * a[1] * k + self.bg,
                            (self.c_min + span * a[2]) * one, (self.c_min + span * a[3]) * one)

    def forward(self, pr, g, base):
        return mixing_tendencies(pr, self.coefficients(pr, g, base), g, base)
