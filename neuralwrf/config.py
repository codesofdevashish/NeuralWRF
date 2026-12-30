"""Versioned, strictly validated experiment configuration. Unknown keys are errors."""
from __future__ import annotations

import dataclasses as dc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = 1


class ConfigError(ValueError):
    pass


@dataclass
class GridConfig:
    nx: int
    nz: int
    lx: float                # [m]
    lz: float                # [m]
    ny: int = 1
    ly: float = 1000.0       # [m]


@dataclass
class TimeConfig:
    dt: float                # [s]
    duration: float          # [s]
    output_interval: float   # [s]
    monitor_interval: float = 60.0    # [s]
    checkpoint_interval: float = 0.0  # [s]; 0 = final only


@dataclass
class NumericsConfig:
    acoustic_substeps: int = 6
    divergence_damping: float = 0.1
    off_centring: float = 0.1
    coriolis_f: float = 0.0
    sponge_depth: float = 0.0
    sponge_rate: float = 0.2
    positive_definite: bool = True
    closure_interval: int = 1        # steps between turbulence-closure calls


@dataclass
class ComputeConfig:
    device: str = "auto"
    dtype: str = "float32"
    threads: int = 0


@dataclass
class ExperimentConfig:
    name: str
    case: str
    grid: GridConfig
    time: TimeConfig
    schema_version: int = SCHEMA_VERSION
    case_options: dict = field(default_factory=dict)
    numerics: NumericsConfig = field(default_factory=NumericsConfig)
    modules: dict = field(default_factory=dict)      # {module_id: {option: value}}
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    seed: int = 0

    def to_dict(self):
        return dc.asdict(self)


_NESTED = {"grid": GridConfig, "time": TimeConfig, "numerics": NumericsConfig, "compute": ComputeConfig}
_TYPES = {"int": int, "float": (int, float), "bool": bool, "str": str, "dict": dict}


def _build(cls, data: Any, where: str):
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    fields = {f.name: f for f in dc.fields(cls)}
    if unknown := set(data) - set(fields):
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(fields)}")
    kw = {}
    for n, f in fields.items():
        if n not in data:
            if f.default is dc.MISSING and f.default_factory is dc.MISSING:
                raise ConfigError(f"{where}: missing required key {n!r}")
            continue
        v = data[n]
        if cls is ExperimentConfig and n in _NESTED:
            v = _build(_NESTED[n], v, f"{where}.{n}")
        else:
            want = _TYPES[f.type]
            if not isinstance(v, want) or (isinstance(v, bool) and f.type != "bool"):
                raise ConfigError(f"{where}.{n}: expected {f.type}, got {v!r}")
            if f.type == "float":
                v = float(v)
        kw[n] = v
    return cls(**kw)


def validate(c: ExperimentConfig) -> ExperimentConfig:
    if c.schema_version != SCHEMA_VERSION:
        raise ConfigError(f"schema_version {c.schema_version} is not supported (this build: {SCHEMA_VERSION})")
    for n in ("lx", "ly", "lz"):
        if getattr(c.grid, n) <= 0:
            raise ConfigError(f"grid.{n} must be positive")
    t = c.time
    if min(t.dt, t.duration, t.output_interval, t.monitor_interval) <= 0:
        raise ConfigError("time.dt, duration, output_interval and monitor_interval must be positive")
    for n in ("duration", "output_interval", "monitor_interval", "checkpoint_interval"):
        r = getattr(t, n) / t.dt
        if abs(r - round(r)) > 1e-6:
            raise ConfigError(f"time.{n} must be a whole number of time steps (dt={t.dt} s)")
    ci = c.numerics.closure_interval
    if ci < 1:
        raise ConfigError("numerics.closure_interval must be at least 1")
    for n in ("duration", "checkpoint_interval"):
        if round(getattr(t, n) / t.dt) % ci:
            raise ConfigError(f"time.{n} must be a multiple of closure_interval * dt = {ci * t.dt} s, "
                              "otherwise a restart would not reproduce the continuous run")
    if c.compute.dtype not in ("float32", "float64"):
        raise ConfigError("compute.dtype must be float32 or float64")
    for m, o in c.modules.items():
        if o is not None and not isinstance(o, dict):
            raise ConfigError(f"modules.{m}: options must be a mapping")
    return c


def from_dict(d: dict) -> ExperimentConfig:
    return validate(_build(ExperimentConfig, d, "config"))


def load(path) -> ExperimentConfig:
    return from_dict(yaml.safe_load(Path(path).read_text()))
