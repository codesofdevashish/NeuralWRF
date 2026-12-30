"""Train the neural closure (or its four-constant ablation) through the solver.

Rollouts grow 240 s -> 480 s -> 900 s. Weights are chosen on the validation events only.
"""
import argparse
import json
from pathlib import Path

import torch

from neuralwrf.closures import NeuralMixedClosure, TunedMixedClosure
from neuralwrf.training import Problem, fit, load_cases
from neuralwrf.training.command import SCHEDULE, record_envelope


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data"); p.add_argument("out")
    p.add_argument("--kind", choices=["neural", "tuned"], default="neural")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--low-memory", action="store_true", help="recompute activations: about 40% of the memory, 1.8 times slower")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    prob, train, val = Problem(), load_cases(a.data, "train"), load_cases(a.data, "val")
    lr = 10 if a.kind == "tuned" else 1                          # four scalars need larger steps than a network
    model = (NeuralMixedClosure if a.kind == "neural" else TunedMixedClosure)(background_K=prob.viscosity)
    hist, best = fit(model, train, val, prob, schedule=[(n, k, r * lr) for n, k, r in SCHEDULE],
                     seed=a.seed, remat=a.low_memory, log=lambda m: print(m, flush=True))
    if a.kind == "neural":
        record_envelope(model, train, prob)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    meta = dict(kind=a.kind, seed=a.seed, best_val=best, history=hist, train_events=train.n, val_events=val.n)
    if a.kind == "neural":
        model.save(a.out, meta)
    else:
        torch.save({"raw": model.raw.detach(), "meta": meta}, a.out)
    print(json.dumps({"best_val": best}))
