"""Generate the 100 m reference runs (55 events, about 10 min on two CPU cores)."""
import argparse
from pathlib import Path

import torch

from neuralwrf.training import make_dataset, sample_cases

STRAKA = dict(amplitude=-15., xr=4000., zr=2000., zc=3000., brunt_vaisala=0., shear=0.)
SETS = dict(
    train=sample_cases(16, 1), val=sample_cases(6, 2),
    test=sample_cases(16, 3) + [STRAKA],                                             # same ranges, unseen events
    ood_warm=sample_cases(8, 4, amplitude=(3., 8.), zc=(1500., 2500.)),              # rising thermals: sign never seen
    ood_strong=sample_cases(8, 5, amplitude=(-24., -18.)))                           # colder than any training event

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    out = Path(p.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for name, params in SETS.items():
        d = make_dataset(params, log=print)
        torch.save({"params": params, "base": vars(d.base), "truth": d.truth}, out / f"data_{name}.pt")
        print(name, d.n, "events")
