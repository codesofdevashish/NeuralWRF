"""Free-running evaluation of trained closures against conventional baselines on held-out events."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from neuralwrf.closures import ConstantK, NeuralMixedClosure, Smagorinsky, TunedMixedClosure
from neuralwrf.training import Problem, evaluate, load_cases
from neuralwrf.training.fit import scales


def tuned(path, bg):
    m = TunedMixedClosure(background_K=bg)
    m.raw.data = torch.load(path, weights_only=True)["raw"]
    return m


def tune_smagorinsky(train, sc, prob, interval):
    """Grid search on the same score and events the network was trained on."""
    best = None
    for cs in (0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25):
        for pr in (1 / 3, 1.0):
            c = Smagorinsky(cs, pr, prob.viscosity)
            v = float(((evaluate(c, train, prob, interval)[0] / sc) ** 2).mean())
            if best is None or v < best[0]:
                best = (v, cs, pr)
    return best


def bootstrap(per_event, ref, n=10000, seed=0):
    """Percent change in mean score relative to ref; events resampled in pairs."""
    r = np.random.default_rng(seed)
    i = r.integers(0, len(ref), (n, len(ref)))
    c = 100 * (per_event[i].mean(1) / ref[i].mean(1) - 1)
    return [100 * (per_event.mean() / ref.mean() - 1), *np.percentile(c, [2.5, 97.5])]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data"); p.add_argument("models"); p.add_argument("out")
    p.add_argument("--interval", type=int, default=4, help="steps between closure calls; 4 was chosen on the validation events")
    a = p.parse_args()
    prob, train = Problem(), load_cases(a.data, "train")
    sc = scales(train)
    sv, cs, pr = tune_smagorinsky(train, sc, prob, a.interval)
    M = Path(a.models)
    closures = {"no_closure": ConstantK(prob.viscosity, True), "smagorinsky": Smagorinsky(cs, pr, prob.viscosity),
                "four_constants": tuned(M / "tuned_0.pt", prob.viscosity),
                **{f"neural_{i}": NeuralMixedClosure.load(M / f"neural_{i}.pt") for i in range(3)}}
    out = {"closure_interval": a.interval, "smagorinsky_tuned": dict(cs=cs, prandtl=pr, train_score=sv), "scales": sc.tolist(), "sets": {}}
    for name in ("val", "test", "ood_warm", "ood_strong"):
        d, res = load_cases(a.data, name), {}
        for k, c in closures.items():
            e, final = evaluate(c, d, prob, a.interval)                       # (T, B, 3)
            finite = bool(torch.isfinite(e).all())
            s = ((e / sc) ** 2).mean((0, 2)).numpy().astype(float)
            res[k] = dict(score=s, finite=finite, rmse=(e ** 2).mean((0, 1)).sqrt().tolist(),
                          rmse_theta_by_time=(e[..., 0] ** 2).mean(1).sqrt().tolist(),
                          mass_drift=float((final.rho_p.double() * 1).mean() - d.state(0, torch.arange(d.n)).rho_p.double().mean()),
                          out_of_range=float(c.out_of_range) if hasattr(c, "out_of_range") else None)
        ref = res["no_closure"]["score"]
        for k, v in res.items():
            v["vs_no_closure_pct"] = bootstrap(v["score"], ref)
            v["events_improved"] = int((v["score"] < ref).sum())
            v["vs_four_constants_pct"] = bootstrap(v["score"], res["four_constants"]["score"])
        mean3 = np.mean([res[f"neural_{i}"]["score"] for i in range(3)], 0)
        res["neural_mean"] = dict(vs_no_closure_pct=bootstrap(mean3, ref), events_improved=int((mean3 < ref).sum()),
                                  vs_four_constants_pct=bootstrap(mean3, res["four_constants"]["score"]), score=mean3)
        out["sets"][name] = {k: {q: (x.tolist() if isinstance(x, np.ndarray) else x) for q, x in v.items()} for k, v in res.items()}
        print(f"\n{name}: {d.n} events; score = normalised mean-square error, change vs no closure [95% CI]")
        for k, v in res.items():
            r = v["vs_no_closure_pct"]
            f = v["vs_four_constants_pct"]
            rm = f"  rmse theta {v['rmse'][0]:.3f} K, u {v['rmse'][1]:.2f}, w {v['rmse'][2]:.2f} m/s" if "rmse" in v else ""
            print(f"  {k:15s} {np.mean(v['score']):.4f}  {r[0]:+6.1f}% [{r[1]:+.1f}, {r[2]:+.1f}]  better on {v['events_improved']}/{d.n}"
                  f"   vs 4 const {f[0]:+.1f}% [{f[1]:+.1f}, {f[2]:+.1f}]{rm}")
    Path(a.out).write_text(json.dumps(out, indent=1))
