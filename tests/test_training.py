import pytest
import torch

from neuralwrf.closures import ConstantK, NeuralMixedClosure
from neuralwrf.dynamics import Dycore
from neuralwrf.training import Problem, coarsen_state, evaluate, make_dataset, rollout, sample_cases
from neuralwrf.training.fit import scales, snapshot_loss

PROB = Problem(lx=12800.0, lz=3200.0, dx_fine=200.0, factor=2, dt_fine=2.0, dt_coarse=4.0, snapshot=20.0, duration=40.0)
CASES = [dict(c, xr=2000., zr=800., zc=1600.) for c in sample_cases(2, 0)]


def test_coarse_graining_commutes_with_the_mass_divergence():
    gf, gc = PROB.grid(False, torch.float64), PROB.grid(True, torch.float64)
    from neuralwrf.cases import density_current
    base, s = density_current(gf, **CASES[0])
    s.U, s.W = torch.randn_like(s.U), torch.randn_like(s.W)
    s.W[:, 0] = s.W[:, -1] = 0
    bc, _ = density_current(gc, **CASES[0])
    fine = Dycore(gf, base).mass_divergence(s.U, s.V, s.W)
    c = coarsen_state(s, 2)
    want = fine.reshape(1, gc.nz, 2, 1, gc.nx, 2).mean((2, 5))
    assert torch.allclose(Dycore(gc, bc).mass_divergence(c.U, c.V, c.W), want, atol=1e-12)


def test_rollout_gradients_reach_the_closure_and_survive_rematerialisation():
    d = make_dataset(CASES, PROB)
    sc = scales(d)
    grads = []
    for remat in (False, True):
        torch.manual_seed(0)
        m = NeuralMixedClosure(background_K=75.0)
        loss = sum(snapshot_loss(s, d.state(it, torch.arange(2)), b, sc) for it, s, b in rollout(m, d, PROB, 0, 2, remat=remat))
        loss.backward()
        grads.append(torch.cat([p.grad.ravel() for p in m.parameters()]))
    assert float(grads[0].abs().max()) > 0
    assert torch.allclose(grads[0], grads[1], rtol=1e-4, atol=1e-7)


def test_training_and_test_events_are_disjoint():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_closure_data import SETS
    seen = [tuple(sorted(c.items())) for v in SETS.values() for c in v]
    assert len(seen) == len(set(seen))


@pytest.mark.slow
def test_shipped_closure_beats_the_baseline_on_an_unseen_event():
    """Guards the released weights together with the solver they were trained in."""
    prob = Problem()
    d = make_dataset(sample_cases(1, 12345), prob)
    sc = scales(d)
    s = [float(((evaluate(c, d, prob, 4)[0] / sc) ** 2).mean()) for c in (ConstantK(75.0, True), NeuralMixedClosure.load())]
    assert s[1] < 0.9 * s[0]
