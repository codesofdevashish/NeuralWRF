"""Conventional closures used as baselines and as building blocks."""
from __future__ import annotations

import torch

from ..constants import G
from .mixing import Coefficients, mixing_tendencies, resolved_gradients, strain_invariants


class Closure:
    """Interface: ``closure(pr, grid, base) -> Tendencies | None``."""
    module_id = "turbulence.none"

    def coefficients(self, pr, g, base):
        return None

    def __call__(self, pr, g, base):
        c = self.coefficients(pr, g, base)
        return None if c is None else mixing_tendencies(pr, c, g, base)


class NoClosure(Closure):
    pass


class ConstantK(Closure):
    module_id = "turbulence.constant_k"

    def __init__(self, K: float = 75.0, full_stress: bool = False, K_scalar: float | None = None,
                 relative_to_base_wind: bool = False):
        self.K, self.full_stress, self.rel = float(K), full_stress, relative_to_base_wind
        self.Ks = self.K if K_scalar is None else float(K_scalar)

    def coefficients(self, pr, g, base):
        one = torch.ones_like(pr["rho"])
        return Coefficients(self.K * one, self.Ks * one, full_stress=self.full_stress, relative_to_base_wind=self.rel)


class Smagorinsky(Closure):
    """Smagorinsky-Lilly eddy viscosity with a stability correction (WRF km_opt=3)."""
    module_id = "turbulence.smagorinsky"

    def __init__(self, cs: float = 0.25, prandtl: float = 1.0 / 3.0, background_K: float = 0.0,
                 max_diffusion_number: float = 0.1):
        self.cs, self.pr, self.bg, self.maxd = float(cs), float(prandtl), float(background_K), max_diffusion_number

    def coefficients(self, pr, g, base):
        thm = pr["thm_p"] + base.theta_m
        grad, gth = resolved_gradients(pr, g, thm)
        S2, _ = strain_invariants(grad)
        N2 = G * gth[2] / base.theta_m
        rate = torch.sqrt((S2 - N2 / self.pr).clamp(min=0) + 1e-20)
        Km = (self.cs * g.delta) ** 2 * rate
        return Coefficients(Km + self.bg, Km / self.pr + self.bg)
