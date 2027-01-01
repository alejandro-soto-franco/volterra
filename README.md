# volterra

![Rust · Active matter](https://img.shields.io/badge/Rust-Active%20matter-26675f?style=flat-square)

Volterra tracks defects in a liquid crystal as it flows over a curved surface. The solver uses [Cartan](https://github.com/alejandro-soto-franco/cartan) for the geometry and discrete exterior calculus for the covariant derivatives in the Beris–Edwards equations.

[Physics](#physics) · [Defect detection](#defect-detection) · [Performance](#performance)

<img src="docs/readme/result.png" width="610" alt="The six volterra runs finish between 47.3 and 48.1 ms. The six open-Qmin runs take 62.912 to 64.708 ms. Each step counts completed runs.">

Each curve counts [six timed runs](bench/results/csv/matched.csv) on an RTX 5060 Laptop GPU on 6 December 2026. The [protocol](BENCHMARKS.md) describes the tuning and timer boundaries for each code. [Figure source](docs/readme/result.tex)

> Install `volterra-py` and import `volterra`. The PyPI project named `volterra` is unrelated. Versions through 0.5.0 appeared as `volterra-nematic`.

<details>
<summary>Packages, documentation and build status</summary>

[![CI](https://github.com/alejandro-soto-franco/volterra/actions/workflows/ci.yml/badge.svg)](https://github.com/alejandro-soto-franco/volterra/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE-MIT)
[![PyPI](https://img.shields.io/pypi/v/volterra-py.svg)](https://pypi.org/project/volterra-py/)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-blue.svg)](Cargo.toml)

</details>

## Physics

Active nematics consist of self-driven elongated units, such as cytoskeletal filaments driven by molecular motors. They develop orientational order spontaneously and generate internal stresses. The nematic order parameter Q is a symmetric traceless rank-2 tensor field. Its topological defects (points in 2D, lines in 3D) have topological charge +/-1/2.

The equations of motion couple Q-tensor dynamics to an incompressible flow field:

```text
(d/dt + u . nabla) Q - S(W, Q) = Gamma * H
rho (d/dt + u . nabla) u = -nabla p + eta Delta u + nabla . sigma
nabla . u = 0
```

Here `H = -delta F / delta Q` is the molecular field from the Landau–de Gennes free energy and `S(W, Q)` is the co-rotation and strain coupling. The active stress `sigma_active = -zeta * Q` drives spontaneous flow.

All derivatives are covariant under the Levi-Civita connection of the background manifold.

## Design

The Laplacian acting on Q is the Lichnerowicz operator: the Bochner connection Laplacian plus a Riemann curvature correction. The background geometry enters the equations of motion exactly.

Differential operators are built from DEC on well-centred Delaunay meshes. Well-centred meshes give diagonal Hodge stars. The Laplace–Beltrami operator is then two sparse {0, +1, -1} matrix-vector products interleaved with diagonal scalings. Simplices are reordered along a Hilbert curve for spatial locality, and field arrays use a structure-of-arrays layout for SIMD.

Time integration is Runge–Kutta of fourth order or higher. The pressure Poisson solve enforces the discrete incompressibility constraint to the accuracy of the numerical solve.

For homogeneous Dirichlet or negatively screened Poisson problems, `volterra_dec::poisson::PoissonSolver::solve_dirichlet_checked` admits only finite, dimensionally valid solutions whose assembled binary64 residual satisfies a caller-specified absolute/relative threshold. This checks the discrete linear system, not continuum discretisation error or an exact floating-point enclosure. The existing unchecked solve remains available for legacy and other boundary conditions. The 0.12 release pins the Cartan 0.12.0 crate family and its lockfile records the resolved dependencies.

## Crate structure

The workspace has six members:

```
volterra          facade crate (start here)
volterra-core     trait definitions and error types
volterra-fd       finite-difference solver on confined Cartesian domains
volterra-dec      DEC physics on triangle meshes: Q-tensor fields, Stokes,
                  semi-Lagrangian advection, Helfrich energy, variational integrators
volterra-braid    defect detection and tracking, braid words, topological entropy
volterra-py       PyO3 bindings  (pip install volterra-py)
```

Two further crates implement the CUDA paths. Each is its own workspace because the
cuda-oxide codegen backend needs a pinned toolchain that the stable workspace
above must not use. Neither is published:

```
volterra-cuda     double-precision CUDA FIRE minimiser for the passive
                  Landau–de Gennes relaxation
volterra-fd-cuda  double-precision CUDA path for the finite-difference solver,
                  checked kernel by kernel against the CPU crate
```

## Defect detection

`volterra_braid::detect_defects_winding` sums the wrapped director increments
around each contour. The charge is topological and needs no threshold. Three points matter to callers.

Memory layout: fields are indexed `qxx[x * ny + y]` with `x` the slow index. A numpy array indexed `[row, column]` is its transpose. Pass `numpy.ascontiguousarray(field.T).ravel()` and treat the mask the same way. An untransposed array returns positions with the axes swapped, and on a non-symmetric field the wrong defects.

Charge: it sums over the cluster in half units. `+1` is a `+1/2` disclination and `+2` an integer `+1` core. Before September 2026 a merged cluster reported only the sign and an integer core read as a half. The sign was always right and the sign filters used by the braid tracking are unaffected.

Contour lattice: the default contours enclose the points at `(x + 1/2, y + 1/2)`. A core on a grid node then shares its singular corner between the surrounding contours. On a merged cluster the charge reads twice too large or the core is lost, according to its sign. `Lattice::Dual` (`dual=True` in Python) first averages `Q` over each 2 by 2 block so that the contours enclose the grid nodes. On an analytic field with cores on grid points this recovers each core at its own position. A solver's own output has cores in general position and uses the default.

Around an integer core the director turns by exactly a right angle between adjacent corners, half the period of a line field. Every bond of a one-cell contour is then a tie. The Rust code and the independent Python oracle in `volterra-braid/oracle/analyse_run.py` break those ties differently and report `+2` against `+2.5` on the same field. Reading an integer core takes a contour wide enough that each bond turns by less than a right angle. Half-integer cores agree exactly. An active nematic produces those.

## Numerical dependencies

volterra depends on [cartan](https://github.com/alejandro-soto-franco/cartan) for Riemannian geometry. Any type implementing `cartan_core::Manifold` can be the simulation domain: the manifolds in cartan (`Sphere<N>`, `SpecialOrthogonal<N>`, `SpecialEuclidean<N>`, flat `Euclidean<N>`) or a user-defined one.

## Status

The Cartesian-grid solver, the DEC manifold solver and `ActiveNematicEngine` (operator-split active nematohydrodynamics on Riemannian 2-manifolds) are implemented. Active turbulence with defect dynamics has been run on flat periodic domains (128x128, full Stokes coupling) and on S^2 (icosphere, 10242 vertices). The engine supports intrinsic (complex line bundle) and extrinsic (Killing operator) discretisations, switchable Stokes backends and implicit diffusion with no diffusive CFL limit.

- **volterra-core** · `ActiveNematicParams`, `NematicParams` (dimensionless Pe/Er/La/Lc), `VError`, `Integrator`
- **volterra-fields** · `QField2D`, `QField3D`, `VelocityField2D/3D`, `ScalarField2D/3D`
- **volterra-solver** · Beris–Edwards (Cartesian + DEC), Stokes (FFT + DEC stream-function), Cahn–Hilliard (ETD), disclination detection, `NematicEngine`, `ActiveNematicEngine` (operator splitting), `NematicField2D` (complex Section\<2\>), `StokesSolver` trait (stream-function + Killing backends)
- **volterra-dec** · `DecDomain<M>`, `QFieldDec`, `ConnectionLaplacian` (spin-2), `CurvedStokesSolver` (biharmonic), `SemiLagrangian` (BVH + RK4 + deformation gradient pullback), epitrochoid/icosphere/torus mesh, `.npy` snapshot export
- **volterra-mars** · MARS experimental system presets and dimensionless groups
- **volterra-py** · PyO3 bindings for all 2D/3D types and runners

## Performance

[BENCHMARKS.md](BENCHMARKS.md) compares the Rust solver (rayon and CUDA) with open-Qmin (C++/CUDA) and Ludwig (C/MPI) on passive Landau–de Gennes relaxation, and times the braid analysis against its Python reference. Every number comes from one run of `bench/run_all.sh`. The table gives the time to reach a residual force of 1e-3 on a 100^3 grid with open-Qmin's own bulk and elastic constants and FIRE constants tuned for each code.

| Device | open-Qmin | volterra | Ratio |
|--------|-----------|----------|-------|
| GPU (RTX 5060 Laptop) | 0.0634 s | 0.0477 s | 1.33 |
| CPU (open-Qmin 1 rank, volterra 16 threads) | 0.4742 s | 0.1364 s | 3.48 |

## Visualisation

`tools/viz/` turns simulation output into video:
- 2D: matplotlib (director field, S colourmap, defect markers)
- 3D: PyVista (isosurfaces, disclination tubes, volume rendering)
- Surfaces: PyVista (director streamlines, defect charge density)
- Video encoding: ffmpeg (h264)

## License

[MIT](LICENSE-MIT)
