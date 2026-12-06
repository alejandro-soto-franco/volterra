# Numerical concurrence of the volterra DEC solver and the CGPO flow-solver

Compares the two solvers at the known-optimal phase points of arXiv:2503.10880:
the cardioid (golden braid) at `(ℓ̃a, ℓ̃c) = (0.0139, 0.0903)` on a 200×200
lattice and the nephroid (silver braid) at `(0.0128, 0.0766)` on 100×100. Each
run takes 1.5×10⁶ steps.

Concurrence has two regimes because fields of a chaotic system diverge
pointwise. Short times compare fields pointwise from a matched initial condition.
Long times compare statistical and topological observables.

## Status

| Piece | State |
|-------|-------|
| SP0: paper-concordant Burau (SI.11–SI.17) | landed (`volterra-braid` entropy.rs; `paper_burau_*`) |
| Braid word + entropy concurrence vs braid_tracker.py | landed earlier (`oracle/compare_cgpo.py`) |
| SP3: dynamical observables (⟨ω⟩ + gyre count, line-stretching entropy) | landed (`observables.py`, self-test passes) |
| SP2: CGPO reference runner (single point, persist Q+u, dump IC, no rm) | landed (`patch_flow_solver.py` → `flow_solver_run.py`); runs at 1.93 ms a step at L=100, 8.2 at L=200 |
| SP1: volterra confined DEC runner (no-slip Stokes + Dirichlet Q) | landed (`volterra.ConfinedRun`, clamped wall); 1.18 ms a step on 1435 vertices |
| Topological concurrence at the published point | landed (`compare_solvers.py`); complement and net charge agree, braid window still short on the lattice |
| SP3: DEC↔Cartesian interpolation + matched-IC pointwise norms | blocked on SP1/SP2 output |
| SP4: viscometric concurrence | deferred |

Machine checks of the paper's analytical claims (braid algebra, Burau, metallic
identities, the Beris–Edwards functional derivative and the free-energy sign)
live in the private `cgpo-review` repository and use SymPy, Cadabra2 and Lean.
They are complete and found two manuscript-level errors.

## Topological concurrence

The nephroid at the published pair `(l_a, l_c) = (0.0128, 0.0766)` maps to
`als = 2` and `ncl = 11.7` at `Lx = 200`. Both walls impose a charge of `+1`:
the lattice mask at `d = 0.99` and the mesh at `d = 0.9`. The constants
(`dt = 1e-4`), the 500-step cadence, the 120000 steps and the 240 frames are the
same for both.

| | complement | net charge | braid entropy |
|---|---|---|---|
| reference lattice | `(4, 2)` in 212 frames | `+1` | 0.000000 |
| conforming mesh | `(4, 2)` in 216 frames | `+1` | 1.762747, silver |

Complement and charge agree. The braid differs: the lattice's four positive
cores have not begun to exchange by `t = 12` while the mesh reaches the silver
braid by `t = 1.65`. Closing the gap needs the published 1.5e6 steps,
about 3.4 hours on the lattice.

Read the reference's frames with `braid_detect_defects_winding`. The other
detector thresholds the saddle-splay density in place of an angle and returns
nothing on a settled field at an angle-sized threshold.

## Commands

```bash
# Dynamical observables, self-test on synthetic flows (no solver needed):
uv run observables.py            # double-gyre -> 2 gyres; extensional -> h=lambda; rotation -> h=0

# Generate the CGPO reference runner, then a short smoke (validates Q+u+IC output):
uv run patch_flow_solver.py
FD_LX=60 FD_LY=60 FD_MAX_STEPS=2000 uv run --with numpy --with numba flow_solver_run.py
```

## Remaining field-level work

1. SP1 confined DEC runner. Items 2 and 3 wait on this runner. The
   runner is the riskiest piece: no-slip DEC Stokes on a bounded flat domain (pressure
   Neumann SI.5) must first match an analytic confined Stokes flow. Dirichlet-Q
   anchoring (SI.2/SI.3) and the epitrochoid mesh follow before the runner
   writes Q and u snapshots.
2. SP2 run. Fix the integer `(als, ncl)` map from `(ℓ̃a, ℓ̃c)`, resolution and
   domain area, then run the full 1.5×10⁶-step golden and nephroid cases and
   archive them to ASF-EX2.
3. SP3 full comparison. Interpolate between DEC and Cartesian grids, compute the
   matched-initial-condition short-time norm `‖Q_v − Q_cgpo‖` and the
   divergence time `t*`, measure the convergence order, and compare the
   long-time observables above on both solvers' output.

The spec states the equations, the parameters and the metric hierarchy.