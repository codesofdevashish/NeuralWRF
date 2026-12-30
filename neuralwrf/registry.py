"""Module manifests, typed contracts and the compatibility engine (fails closed)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from . import API_VERSION
from .state import VARIABLES


class CompatibilityError(ValueError):
    """Raised when a module set cannot be run together. Never downgraded to a warning."""


@dataclass(frozen=True)
class Port:
    name: str
    units: str
    grid_location: str


@dataclass(frozen=True)
class Manifest:
    id: str
    version: str
    maturity: str                              # experimental | verified | validated
    slot: str                                  # at most one active module per slot
    factory: Callable[..., Any] = field(repr=False)
    requires: Sequence[str] = ()               # "id" or "id >= x.y"
    conflicts: Sequence[str] = ()
    inputs: Sequence[Port] = ()
    species: Sequence[str] = ()                # scalars the module needs carried
    conserves: Sequence[str] = ()
    tested_precision: Sequence[str] = ("float32", "float64")
    supports_2d: bool = True
    api_version: int = API_VERSION
    envelope: str = ""                         # validity statement shown to the user


REGISTRY: dict[str, Manifest] = {}


def register(m: Manifest) -> Manifest:
    if m.id in REGISTRY:
        raise CompatibilityError(f"module id {m.id!r} is already registered")
    for p in m.inputs:
        if p.name not in VARIABLES:
            raise CompatibilityError(f"{m.id}: unknown variable {p.name!r}")
        units, loc, _ = VARIABLES[p.name]
        if (p.units, p.grid_location) != (units, loc):
            raise CompatibilityError(f"{m.id}: {p.name} declared as [{p.units}] at {p.grid_location}, "
                                     f"registry has [{units}] at {loc}")
    REGISTRY[m.id] = m
    return m


def _ver(s):
    return tuple(int(x) for x in s.split("."))


def resolve(ids: Sequence[str], *, precision: str = "float32", is_2d: bool = False,
            registry: Mapping[str, Manifest] | None = None) -> list[Manifest]:
    """Return modules in dependency order or raise CompatibilityError."""
    reg = REGISTRY if registry is None else registry
    for i in ids:
        if i not in reg:
            raise CompatibilityError(f"unknown module {i!r}; available: {sorted(reg)}")
    active, order, visiting = set(ids), [], []

    def visit(i):
        if i in visiting:
            raise CompatibilityError("dependency cycle: " + " -> ".join(visiting[visiting.index(i):] + [i]))
        if reg[i] in order:
            return
        visiting.append(i)
        for req in reg[i].requires:
            name, _, ver = (p.strip() for p in req.partition(">="))
            if name not in reg:
                raise CompatibilityError(f"{i} requires {name}, which is not installed")
            if name not in active and reg[name].slot != "core":
                raise CompatibilityError(f"{i} requires {name}; add it to the configuration explicitly")
            if ver and _ver(reg[name].version) < _ver(ver):
                raise CompatibilityError(f"{i} requires {name} >= {ver}, found {reg[name].version}")
            visit(name)
        visiting.pop()
        order.append(reg[i])

    for i in ids:
        visit(i)
    slots: dict[str, str] = {}
    for m in order:
        if m.slot != "core" and m.slot in slots:
            raise CompatibilityError(f"{m.id} and {slots[m.slot]} both fill slot {m.slot!r}")
        slots[m.slot] = m.id
        if m.api_version != API_VERSION:
            raise CompatibilityError(f"{m.id} targets module API {m.api_version}, this build has {API_VERSION}")
        for c in m.conflicts:
            if any(o.id == c for o in order):
                raise CompatibilityError(f"{m.id} conflicts with {c}")
        if precision not in m.tested_precision:
            raise CompatibilityError(f"{m.id} is not tested in {precision}")
        if is_2d and not m.supports_2d:
            raise CompatibilityError(f"{m.id} does not support 2-D slices")
    return order


def _install_builtin():
    from .closures import ConstantK, NeuralMixedClosure, NoClosure, Smagorinsky
    from .physics import Kessler
    wind = (Port("u", "m s-1", "x_face"), Port("v", "m s-1", "y_face"), Port("w", "m s-1", "z_face"),
            Port("theta_m", "K", "centre"), Port("rho_d", "kg m-3", "centre"))
    dyn = ("core.dynamics >= 0.1",)
    cons = ("mass", "momentum", "heat", "water")
    register(Manifest("core.dynamics", "0.1.0", "verified", "core", lambda: None,
                      conserves=("mass", "heat", "water"),
                      envelope="Cartesian, flat lower boundary, periodic sides; dry benchmarks in docs/VERIFICATION.md"))
    register(Manifest("turbulence.none", "0.1.0", "verified", "turbulence", NoClosure, requires=dyn))
    register(Manifest("turbulence.constant_k", "0.1.0", "verified", "turbulence", ConstantK, requires=dyn,
                      inputs=wind, conserves=cons, envelope="Prescribed viscosity for benchmarks"))
    register(Manifest("turbulence.smagorinsky", "0.1.0", "experimental", "turbulence", Smagorinsky, requires=dyn,
                      inputs=wind, conserves=cons, envelope="Near-isotropic grids in the LES range; no surface layer"))
    register(Manifest("turbulence.neural_mixed", "0.1.0", "experimental", "turbulence", NeuralMixedClosure.load,
                      requires=dyn, inputs=wind, conserves=cons,
                      envelope="Trained on dry 2-D density currents at 400 m; see docs/CLOSURE_CARD.md"))
    register(Manifest("microphysics.kessler", "0.1.0", "experimental", "microphysics", Kessler, requires=dyn,
                      inputs=(Port("theta", "K", "centre"), Port("p", "Pa", "centre"), Port("qv", "kg kg-1", "centre"),
                              Port("qc", "kg kg-1", "centre"), Port("qr", "kg kg-1", "centre")),
                      species=("qv", "qc", "qr"), conserves=("mass", "water"),
                      envelope="Warm rain only; no ice, so deep-convective anvils and cold pools are approximate"))


_install_builtin()
