# Design of the v0.1 core

This document freezes the decisions listed in section 21 of the project specification for version 0.1 and records where the code differs from WRF-ARW.

## Decisions

| Specification question | v0.1 decision | Reason |
|---|---|---|
| Compressible or reduced equations | Fully compressible, non-hydrostatic, flux form | It is the long-term target, so nothing has to be thrown away later |
| Vertical coordinate | Height, flat lower boundary, stretched levels allowed | Verification first; the terrain-following metric terms are the first job of phase P3 |
| Horizontal grid | Cartesian Arakawa C-grid, periodic sides | Same staggering as WRF; no map factors yet |
| Discretisation | 5th-order upwind horizontal and 3rd-order upwind vertical advection, 2nd-order pressure gradient | WRF-ARW defaults |
| Time integration | Split-explicit RK3 with vertically implicit acoustic sub-steps | WRF-ARW strategy; time step set by advection, not sound |
| Physics training target | Coarse-grained states from the same solver at 4x resolution | Target and model share equations, so the error being learned is a resolution error |
| Stochastic closure, ocean, chemistry, data assimilation | Not in v0.1 | Gate order |
| Framework | PyTorch | CPU, CUDA and Apple GPU from one source; automatic differentiation |

## Equations

Prognostic variables per unit volume, with dry density ρ, θm = θ(1 + Rv/Rd qv) and qt = Σq:

```
∂ρ/∂t      = -∇·(ρV)
∂(ρu)/∂t   = -∇·(ρV u) - (1/(1+qt)) ∂p'/∂x + f ρ(v - v_g) + F_u
∂(ρv)/∂t   = -∇·(ρV v) - (1/(1+qt)) ∂p'/∂y - f ρ(u - u_g) + F_v
∂(ρw)/∂t   = -∇·(ρV w) - (1/(1+qt)) [∂p'/∂z + g ρm'] + F_w
∂(ρθm)/∂t  = -∇·(ρV θm) + F_θ + H_micro
∂(ρq_n)/∂t = -∇·(ρV q_n) + F_q + S_n
p          = p0 (Rd ρθm / p0)^γ ,   ρm = ρ(1+qt)
```

Primes are departures from a base state that satisfies the *discrete* hydrostatic equation, so a resting atmosphere stays at rest exactly, including in float32 and on stretched levels.

## One time step

1. The closure and other slow physics are evaluated once, from the state at the start of the step.
2. Three RK stages (Δt/3, Δt/2, Δt). Each computes slow tendencies and then takes 1, n/2 or n acoustic sub-steps on the departures from that stage.
3. In each sub-step u and v are advanced explicitly, then w, ρ and ρθm implicitly in the vertical (one tridiagonal solve per column, factorised once per stage).
4. Scalars use the sub-step-averaged mass fluxes, so a uniform scalar stays uniform and scalar mass is conserved. The last stage applies the positive-definite limiter.
5. Microphysics is applied last, as in WRF.

## Differences from WRF-ARW

- Height coordinate instead of hybrid terrain-following dry-mass coordinate. No terrain, map projection, nesting or open lateral boundaries.
- Dissipation of kinetic energy is not returned as heat, so total energy is monitored and not conserved.
- Physics present: constant-K, Smagorinsky and one learned mixing closure; Kessler warm rain. **No** ice microphysics, boundary-layer scheme, surface layer, land surface, radiation or cumulus scheme.

## Where a learned component may act

A closure returns bounded coefficients. `closures/mixing.py` turns them into face fluxes, and only the divergence of those fluxes reaches the solver. The network cannot change pressure gradient, buoyancy, Coriolis force or continuity, and conservation holds even with random weights (tested).

## Module rules

`registry.py` holds a manifest for each module: version, maturity, slot, dependencies, conflicts, input variables with units and grid location, carried species, conserved quantities, tested precisions and a validity statement. Unit or location mismatches, dependency cycles, double-filled slots and untested precisions stop the run before memory is allocated. Loading third-party plugins is not implemented; signing and isolation (specification 10.4) must come first.

## References

- Wicker & Skamarock 2002, split-explicit RK3, https://doi.org/10.1175/1520-0493(2002)130%3C2088:TSMFEM%3E2.0.CO;2
- Klemp, Skamarock & Dudhia 2007, conservative acoustic sub-stepping, https://doi.org/10.1175/MWR3440.1
- Skamarock 2006, positive-definite limiter, https://doi.org/10.1175/MWR3170.1
- Klemp, Dudhia & Hassiotis 2008, implicit w damping layer, https://doi.org/10.1175/2008MWR2596.1
- Klemp & Wilhelmson 1978, warm-rain formulation, https://doi.org/10.1175/1520-0469(1978)035%3C1070:TSOTDC%3E2.0.CO;2
