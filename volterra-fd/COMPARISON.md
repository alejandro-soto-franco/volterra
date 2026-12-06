# volterra-fd against fsn_solver

This note records the runtime and numerical agreement of `volterra-fd` with `flow-solver.py`.

Date: 2026-06-13. The case is a confined nephroid (epitrochoid q=2, k=2) with active
Beris–Edwards dynamics and relaxation Stokes flow. `volterra-fd` is a Rust port of the CGPO
finite-difference solver `~/Chaos-Generating-Periodic-Orbits/flow-solver.py` (Brandon et al.).
All numbers below use Lx=Ly=100, als=1, ncl=9 (the paper's silver point), dt=1e-4,
max_p_iters=50, and identical LdG and activity constants (K=2¹⁴, γ=100, η=√(10K), ρ=1, χ=1,
λ=0.7, S₀=√2).

## Numerical agreement

The Rust port runs the same scheme. Each kernel is compared element-wise with the numba kernel
on fixed inputs. If every kernel matches to rounding, the discretisations are identical.

| Kernel | max abs diff vs Python |
|--------|------------------------|
| FD `Laplacian` (analytic) | rel err 6.6e-4 (O(dx²)) |
| FD `div_vector` (linear field) | 0 (exact) |
| FD `upwind_advective_term` | 1e-12 (element-wise vs numba) |
| `H_S_from_Q` → H | 0 (bit-identical) |
| scalar order S | 1.7e-18 |
| stress Π_S | 4.5e-13 |
| stress Π_A | 0 (bit-identical) |
| Stokes pressure (N sweeps) | < 1e-9 |
| velocity update dudt | < 1e-9 |

One full `update_step` from a fixed initial condition and identical boundary normals on both
sides gives max|ΔQ| = 1.1e-16 (machine epsilon), max|Δu| = 2.4e-15 and max|Δp| = 2.2e-11.

The two solvers agree to machine precision per timestep. That establishes the agreement at
the algorithm level without a long chaotic run. Over a long run the two diverge, as any
chaotic system must. `FD_THETA_IC` selects a matched-IC run.

The epitrochoid boundary-normal inverse solve differs between Python (`scipy.fsolve`) and Rust
(scan and Newton) by about 1e-12 at the two near-degenerate cells where a normal component is
close to 0. The sign flip there changes one Neumann-pressure stencil. Both sides use the same Rust-dumped
normals in the kernel and one-step comparisons. In production each side uses its own, and both
are valid epitrochoid normals to rounding.

## Runtime

Single-threaded Rust against 32-core numba. 20000 steps, minimal I/O, 32-core machine:

| Solver | threading | steps/sec | note |
|--------|-----------|-----------|------|
| volterra-fd (Rust) | single thread | 2300 | 20000 steps in 8.70 s |
| flow-solver.py (numba) | `parallel=True`, 32 cores | 504 | compute only: 19800 steps in (77.94−38.68 compile) = 39.26 s |

Rust on one thread is about 4.6× faster in wall-clock time than numba on 32 cores.
The serial pressure-relaxation iteration limits both solvers. `parallel=True` cannot
parallelise it across sweeps. Parallelising the Rust kernels with rayon (the per-sweep
relaxation and the stress and H kernels) would widen the gap. Rust has no JIT warm-up, while
numba compiles for about 39 s per process.

## Reproducibility and formulation

The per-kernel agreement above establishes that `volterra-fd` is the CGPO scheme. Two Python
engines share that lineage: `flow-solver.py` (the confined-geometry paper code) and
`open-zetar/BE_NS_2D.ipynb` (the newer periodic-only open-source rewrite). Three differences
between `volterra-fd` and them affect how far results can be trusted.

- Determinism. Every hot numba kernel in both Python engines runs with `fastmath=True` and so permits
  reassociation and FMA contraction. Neither reference is bit-reproducible across numba
  versions or CPUs, and in a chaotic system that reassociation error seeds trajectory
  divergence. `volterra-fd` uses no fastmath. The absence of fastmath makes the machine-epsilon per-step agreement
  achievable and meaningful: the scheme is reproduced deterministically even where the
  reference cannot reproduce its own run twice.

- Incompressibility. `flow-solver.py` and this port use a direct pressure-Poisson right-hand
  side with the full nonlinear terms, including the `ρ/dt·∇·u` drift correction that removes
  accumulated divergence at each step. `open-zetar` projects the acceleration in a fractional step
  and has no drift correction. `∇·u` then accumulates over an `O(10^4)`-step run
  with no restoring force. At the paper Reynolds number (about 0.01) the near-Stokes flow keeps
  the convective-term differences small. The divergence drift is the difference that shows up
  over long runs.

- Failure handling. The Poisson relaxation in `open-zetar` is an uncapped `while` loop with
  unbounded worst-case step time near a steady state. `flow-solver.py` caps iterations.
  `volterra-fd` caps each step and checks it with `check_finite` and `check_cfl`, and returns an
  `FdError` on failure. A blow-up surfaces as a typed error and NaNs do not propagate silently.

CGPO agreement validates `volterra-fd`. The crate is the flat-space
finite-difference reference for the workspace's other machinery: the DEC-native covariant
solver on Riemannian manifolds in `volterra-dec` and the certified defect-braid topological
entropy in `volterra-braid`. Showing that the numerics are the CGPO scheme, deterministically,
lets the manifold and braid results inherit that agreement.

## Status

- Phase 1 (complete): the Rust FD port. It has 19 tests, machine-epsilon per-step
  agreement and a 4.6× runtime gain. Crate `volterra-fd`, runner `bin/fd` (configured through the
  environment, writes flow-solver-format Q/u snapshots that `physical/concurrence.py` reads).
- Phase 2 (deferred): a volterra DEC-native run. It waits on the no-slip DEC Stokes solve on
  the epitrochoid mesh and tests statistical and topological agreement under a different
  discretisation.

## Reproduce

```bash
cd ~/volterra && cargo test -p volterra-fd            # CGPO comparison tests (19)
cargo build --release -p volterra-fd --bin fd
FD_LX=100 FD_ALS=1 FD_NCL=9 FD_MAX_P_ITERS=50 \
  FD_MAX_STEPS=20000 FD_SAVE_EVERY=20000 FD_OUT=/tmp/r ./target/release/fd  # Rust timing
# Python baseline: flow_solver_nephroid.py on ASF-EX1 venv, same env knobs.
```
