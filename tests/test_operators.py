import numpy as np
import torch

from neuralwrf import operators as op


def test_reconstruction_is_exact_for_constants_and_reduces_to_known_stencils():
    q = torch.full((1, 5, 1, 16), 3.0, dtype=torch.float64)
    m = torch.randn(1, 5, 1, 16, dtype=torch.float64)
    assert torch.allclose(op.left_flux5(q, m, op.X), 3 * m, atol=1e-14)
    assert torch.allclose(op.z_flux3(q, m[:, 1:], 0.5, 0.5), 3 * m[:, 1:], atol=1e-14)
    # upwind weights for positive and negative flow, read off with unit impulses
    e = torch.eye(12, dtype=torch.float64)
    one = torch.ones_like(e)
    w = op.left_flux5(e, one, op.X)[:, 6]
    assert torch.allclose(w[3:8] * 60, torch.tensor([2., -13., 47., 27., -3.], dtype=torch.float64))
    w = op.left_flux5(e, -one, op.X)[:, 6]
    assert torch.allclose(w[4:9] * -60, torch.tensor([-3., 27., 47., -13., 2.], dtype=torch.float64))


def _order(err):
    return np.log2(np.array(err[:-1]) / np.array(err[1:]))


def test_horizontal_flux_divergence_is_fifth_order():
    err = []
    for n in (16, 32, 64):
        h = 1.0 / n
        x = (torch.arange(n, dtype=torch.float64) + 0.5) * h
        # cell averages of sin(2 pi x): the finite-volume reading of the scheme
        q = (torch.cos(2 * np.pi * (x - h / 2)) - torch.cos(2 * np.pi * (x + h / 2))) / (2 * np.pi * h)
        d = op.right_diff(op.left_flux5(q[None], torch.ones(1, n, dtype=torch.float64), op.X), op.X, h)[0]
        ex = (torch.sin(2 * np.pi * (x + h / 2)) - torch.sin(2 * np.pi * (x - h / 2))) / h
        err.append(float((d - ex).abs().max()))
    assert _order(err)[-1] > 4.8


def test_vertical_reconstruction_is_third_order():
    err = []
    for n in (32, 64, 128):
        h = 1.0 / n
        z = (torch.arange(n, dtype=torch.float64) + 0.5) * h
        q = (torch.cos(2 * np.pi * (z - h / 2)) - torch.cos(2 * np.pi * (z + h / 2))) / (2 * np.pi * h)
        f = op.z_flux3(q.reshape(-1, 1, 1), torch.ones(n - 1, 1, 1, dtype=torch.float64), 0.5, 0.5).ravel()
        ex = torch.sin(2 * np.pi * (torch.arange(1, n, dtype=torch.float64) * h))
        err.append(float((f - ex)[1:-1].abs().max()))
    assert _order(err)[-1] > 2.8


def test_tridiagonal_matches_dense_solve():
    n = 17
    a, b, c, r = (torch.randn(2, n, 3, 4, dtype=torch.float64) for _ in range(4))
    b = b + 6
    x = op.Tridiagonal(a, b, c).solve(r)
    for i in np.ndindex(2, 3, 4):
        s = (i[0], slice(None), i[1], i[2])
        M = torch.diag(b[s]) + torch.diag(a[s][1:], -1) + torch.diag(c[s][:-1], 1)
        assert torch.allclose(M @ x[s], r[s], atol=1e-12)
