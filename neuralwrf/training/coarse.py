"""Conservative coarse-graining between nested C-grids.

Cell quantities are volume means. Face momenta are *area means over the coarse
face*, so the coarse-grained mass fluxes satisfy the coarse discrete continuity
equation exactly and the target is a state the coarse solver could hold.
"""
from __future__ import annotations

from dataclasses import fields

import torch

from ..state import BaseState, State


def _block(t, n, dim):
    s = list(t.shape)
    d = dim % t.ndim
    return t.reshape(*s[:d], s[d] // n, n, *s[d + 1:]).mean(d + 1)


def coarsen_state(s: State, n: int) -> State:
    """x-z slices with uniform layers; perturbations are kept relative to each grid's own base state."""
    if s.U.shape[-2] != 1:
        raise NotImplementedError("coarse-graining is implemented for x-z slices")
    cell = lambda t: _block(_block(t, n, -1), n, -3)
    return State(rho_p=cell(s.rho_p), Th_p=cell(s.Th_p), V=cell(s.V), Q=cell(s.Q),
                 U=_block(s.U[..., ::n], n, -3), W=_block(s.W[..., ::n, :, :], n, -1),
                 rain=_block(s.rain, n, -1), time=s.time, step=0)


def stack_base(bases) -> BaseState:
    """One batched base state (B, nz, 1, 1) from several columns."""
    return BaseState(**{f.name: torch.stack([getattr(b, f.name) for b in bases]) for f in fields(BaseState)})
