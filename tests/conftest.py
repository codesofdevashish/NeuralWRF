import pytest
import torch

from neuralwrf.dynamics import Dycore, DynamicsOptions
from neuralwrf.grid import Grid


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def grid2d(nx=64, nz=20, lx=12800.0, lz=4000.0, **kw):
    kw.setdefault("dtype", torch.float64)
    return Grid.uniform(nx, 1, nz, lx, 1000.0, lz, **kw)


def integrate(core, s, dt, n, closure=None, micro=None):
    from neuralwrf.simulation import Model
    m = Model(core, closure, micro)
    with torch.no_grad():
        for _ in range(n):
            s = m.step(s, dt)
    return s


def core_for(g, base, **kw):
    return Dycore(g, base, DynamicsOptions(**kw))
