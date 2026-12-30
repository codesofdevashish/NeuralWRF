"""Cartesian Arakawa C-grid with Lorenz vertical staggering.

Index convention (all arrays end in ``[..., z, y, x]``):

=========  ======================  ==========================
location   shape                   position of element (k,j,i)
=========  ======================  ==========================
centre     (nz,   ny, nx)          (x_i, y_j, z_k)
x_face     (nz,   ny, nx)          (x_i - dx/2, y_j, z_k)
y_face     (nz,   ny, nx)          (x_i, y_j - dy/2, z_k)
z_face     (nz+1, ny, nx)          (x_i, y_j, zf_k)
=========  ======================  ==========================

Lateral boundaries are periodic. The lower and upper boundaries are rigid lids.
``ny == 1`` gives a 2-D x-z slice and every y-derivative is skipped.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class Grid:
    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    zf: np.ndarray                      # vertical interface heights, length nz+1 [m]
    device: torch.device = torch.device("cpu")
    dtype: torch.dtype = torch.float32
    # derived, filled in __post_init__
    dz: torch.Tensor = field(init=False, repr=False)       # layer thickness (nz,1,1)
    dzf: torch.Tensor = field(init=False, repr=False)      # centre spacing at interior faces (nz-1,1,1)
    w_up: torch.Tensor = field(init=False, repr=False)     # weight of the cell above an interior face
    w_dn: torch.Tensor = field(init=False, repr=False)     # weight of the cell below an interior face

    def __post_init__(self):
        self.zf = np.asarray(self.zf, dtype=np.float64)
        if self.zf.shape != (self.nz + 1,):
            raise ValueError(f"zf must have nz+1={self.nz + 1} entries, got {self.zf.shape}")
        if np.any(np.diff(self.zf) <= 0):
            raise ValueError("vertical interfaces must increase strictly")
        if min(self.nx, self.ny, self.nz) < 1 or self.nz < 4:
            raise ValueError("need nx, ny >= 1 and nz >= 4")
        if self.nx < 6 or 1 < self.ny < 6:
            raise ValueError("fifth-order advection needs at least 6 cells in each active horizontal direction")
        self.zc = 0.5 * (self.zf[1:] + self.zf[:-1])
        dz = np.diff(self.zf)
        dzf = np.diff(self.zc)
        t = lambda a: torch.as_tensor(a, dtype=self.dtype, device=self.device).reshape(-1, 1, 1)
        self.dz, self.dzf = t(dz), t(dzf)
        self.w_up, self.w_dn = t(0.5 * dz[:-1] / dzf), t(0.5 * dz[1:] / dzf)
        self.w_up_np, self.w_dn_np = 0.5 * dz[:-1] / dzf, 0.5 * dz[1:] / dzf

    # -- constructors ------------------------------------------------------
    @classmethod
    def uniform(cls, nx, ny, nz, lx, ly, lz, **kw) -> "Grid":
        return cls(nx, ny, nz, lx / nx, ly / ny, np.linspace(0.0, lz, nz + 1), **kw)

    # -- metadata ----------------------------------------------------------
    @property
    def is_2d(self) -> bool:
        return self.ny == 1

    @property
    def x(self):
        return (np.arange(self.nx) + 0.5) * self.dx

    @property
    def y(self):
        return (np.arange(self.ny) + 0.5) * self.dy

    @property
    def cell_volume(self) -> torch.Tensor:
        return self.dx * self.dy * self.dz

    @property
    def delta(self) -> torch.Tensor:
        """Filter width used by subgrid closures [m]."""
        if self.is_2d:
            return (self.dx * self.dz) ** 0.5
        return (self.dx * self.dy * self.dz) ** (1.0 / 3.0)

    def to(self, dtype=None, device=None) -> "Grid":
        return Grid(self.nx, self.ny, self.nz, self.dx, self.dy, self.zf,
                    device=device or self.device, dtype=dtype or self.dtype)
