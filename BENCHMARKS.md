# Performance benchmarks

This document compares volterra's passive Landau–de Gennes relaxation on a 3D periodic grid with open-Qmin (CPU and CUDA) and Ludwig, and times volterra's braid analysis against its Python reference. Every number comes from one run of `bench/run_all.sh` on 2026-12-06. volterra is at `f1b53f3` (base `f1b53f3`) and open-Qmin at `eb46e1b` on the local branch `benchmark/fire-tuning-cli`. Machine: AMD Ryzen 9 8940HX with Radeon Graphics (32 threads, 16 cores), 30 GiB RAM, NVIDIA GeForce RTX 5060 Laptop GPU (8151 MiB, compute capability 12.0, driver 620.73.04), CUDA toolkit 13.3, Fedora release 44 (Forty Four), Linux 7.3.6-200.fc44.x86_64, rustc 1.98.1 (volterra-cuda: rustc 1.99.1), Open MPI 5.0.9. To reproduce, run `bench/run_all.sh`. The run took 39 minutes.

The desktop on this machine drives a 4K monitor at 240 Hz from the same GPU that runs the CUDA rows. This adds noise to every GPU timing. Before each GPU timing the script checks with `nvidia-smi --query-compute-apps` that no other compute process occupies the device. All 80 checks in this run found it free. The CPU rows waited for the one-minute load average to fall under 3.

## Method

- Physics. Landau–de Gennes free energy on a 100^3 periodic cubic grid (1,000,000 sites), one elastic constant, no activity, no flow. volterra's constants are open-Qmin's own defaults under the mapping `a_landau = 2a`, `b_landau = b`, `c_landau = 2c`, `k_r = L1`. They are `a_landau = -0.344`, `b_landau = -2.12`, `c_landau = 3.46` and `k_r = 4.64`. The timestep is `dt = 0.0005` and the uniaxial equilibrium is `S0 = 0.5866`.
- Initial condition. A fully random director field at magnitude `S0` on both sides. The two codes use different random number generators and start from different random fields.
- Target. Both codes stop when `sqrt(sum_i |f_i|^2) / N` reaches `1e-3`. The residual is open-Qmin's own quantity and volterra evaluates the same formula (`volterra_fd::fire::force_max_metric`).
- FIRE constants. "Defaults" are open-Qmin's own (`deltaTInc=1.1, alphaDec=0.9, nMin=4`) on both sides. "Tuned" are the constants that earlier sweeps found by one procedure on each side: `deltaTInc=2.0, alphaDec=0.99, nMin=0` for open-Qmin and `deltaTInc=2.5, alphaDec=0.7, nMin=0` for volterra (`FireParams::matched_tuned`). This run does not repeat the sweeps. open-Qmin takes the tuned constants through the flags `--fireDeltaTInc`, `--fireAlphaDec` and `--fireNMin` of a local, benchmark-only patch.
- What the time covers. open-Qmin reports its `minimization` profiler time. The timer starts at the first force evaluation. On the GPU that covers the host-to-device copy of the initial field. The timer excludes process start-up, MPI initialisation, CUDA context creation and initial-field generation. For volterra on the GPU the timer wraps `Device::fire_minimize`. That call performs the host-to-device upload, every iteration and the read-back of the field. The timer excludes `Device::new` (context and module load) and one untimed warm-up. For volterra on the CPU the timer wraps `fire_minimize_3d_par`. That call clones the initial field and evaluates the first force. The timer excludes initial-field generation and one untimed warm-up. Process start-up appears in the memory section.
- Repeats. Rows have six timed repeats on the GPU and three on the CPU. Tables report the mean and add minimum and maximum columns where listed.
- Correctness. Before timing, `volterra-cuda` compares the GPU minimiser with the CPU one (N=8 to full convergence, N=100 at the target, for every preset it times) and exits without timing if a check fails. All 6 comparisons in this run passed, the largest difference in `Q` being 3.6e-16.
- Builds. open-Qmin runs from `build-cuda` of its checkout (`-DCMAKE_CUDA_ARCHITECTURES=120a`, g++-15) on the GPU, and from a CPU-only build of the same checkout (`-DDISABLE_CUDA=ON`, Release) on the CPU. volterra's CPU code is the stable workspace in release mode. volterra's GPU code is `volterra-cuda`, built with cargo-oxide for the device's architecture.

## Matched-physics relaxation against open-Qmin

| Code | Configuration | FIRE constants | Steps | Mean (s) | Min (s) | Max (s) | Repeats |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| open-Qmin | GPU | `deltaTInc=2.0, alphaDec=0.99, nMin=0` | 15 | 0.0634 | 0.0629 | 0.0647 | 6 |
| volterra | GPU, fused bookkeeping | `deltaTInc=2.5, alphaDec=0.7, nMin=0` | 16 | 0.0477 | 0.0473 | 0.0481 | 6 |
| volterra | GPU, split bookkeeping | `deltaTInc=2.5, alphaDec=0.7, nMin=0` | 16 | 0.0611 | 0.0604 | 0.0618 | 6 |
| open-Qmin | CPU, 1 rank | `deltaTInc=2.0, alphaDec=0.99, nMin=0` | 17 | 0.4742 | 0.4698 | 0.4821 | 3 |
| volterra | CPU, 32 threads | `deltaTInc=2.5, alphaDec=0.7, nMin=0` | 16 | 0.1330 | 0.1307 | 0.1373 | 3 |
| volterra | CPU, 16 threads | `deltaTInc=2.5, alphaDec=0.7, nMin=0` | 16 | 0.1364 | 0.1343 | 0.1387 | 3 |
| volterra | CPU, 1 thread | `deltaTInc=2.5, alphaDec=0.7, nMin=0` | 16 | 0.3590 | 0.3583 | 0.3595 | 3 |

With tuned constants on both sides, volterra's GPU minimiser reaches the target in 0.0477 s against open-Qmin's 0.0634 s (ratio 1.33). The step counts are 15 for open-Qmin and 16 for volterra. On the CPU volterra takes 0.1330 s at 32 threads against 0.4742 s for one open-Qmin rank (ratio 3.57). With one thread volterra takes 0.3590 s (ratio 1.32). Sixteen threads take 0.1364 s and thirty-two 0.1330 s. A 32-thread pool works as a 16-thread one because the CPU sweeps run at most one worker per physical core. The split-bookkeeping row is the same minimiser with five bookkeeping kernels where the fused path has two. Fusing them cuts the GPU time by 20.8 per cent. Both paths take the same steps and their converged fields differ by 8.327e-17.

| Code | Configuration | FIRE constants | Steps | Mean (s) | Min (s) | Max (s) | Repeats |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| open-Qmin | GPU | `deltaTInc=1.1, alphaDec=0.9, nMin=4` | 55 | 0.1912 | 0.1897 | 0.1926 | 6 |
| volterra | GPU | `deltaTInc=1.1, alphaDec=0.9, nMin=4` | 56 | 0.1227 | 0.1182 | 0.1420 | 6 |
| open-Qmin | CPU, 1 rank | `deltaTInc=1.1, alphaDec=0.9, nMin=4` | 54 | 1.4685 | 1.4522 | 1.4952 | 3 |
| volterra | CPU, 16 threads | `deltaTInc=1.1, alphaDec=0.9, nMin=4` | 56 | 0.4003 | 0.3935 | 0.4039 | 3 |
| volterra | CPU, 1 thread | `deltaTInc=1.1, alphaDec=0.9, nMin=4` | 56 | 1.1212 | 1.1206 | 1.1219 | 3 |

With open-Qmin's own FIRE constants on both sides the ratios are 1.56 on the GPU (0.1227 s against 0.1912 s) and 3.67 on the CPU at 16 threads (0.4003 s against 1.4685 s). The one-thread ratio is 1.31 (1.1212 s). Step counts are 55 and 56 on the GPU, and 54 and 56 on the CPU. Tuning shortens each of the four runs by a factor of 2.6 to 3.1.

The MPI rank sweep did not run. Every `mpirun` launch of open-Qmin hung while the ranks opened a connection to the PMIx server over the machine's Ethernet address, a connection that times out inside the environment that ran this benchmark. `run_all.sh` probes `mpirun` first, skips the rank rows when the probe fails, and runs them where it works. The one-rank rows above are the open-Qmin CPU figures.

## Per-step throughput by grid size

| N | Sites | Steps | volterra CPU Euler | volterra CPU FIRE | volterra GPU FIRE | open-Qmin CPU FIRE | open-Qmin GPU FIRE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 8,000 | 1000 | 0.0028 | 0.0046 | 0.0043 | 0.0152 | 0.0077 |
| 30 | 27,000 | 1000 | 0.0026 | 0.0039 | 0.0023 | 0.0156 | 0.0037 |
| 50 | 125,000 | 500 | 0.0021 | 0.0046 | 0.0017 | 0.0162 | 0.0023 |
| 75 | 421,875 | 200 | 0.0017 | 0.0046 | 0.0019 | 0.0243 | 0.0026 |
| 100 | 1,000,000 | 100 | 0.0023 | 0.0072 | 0.0020 | 0.0273 | 0.0033 |
| 150 | 3,375,000 | 40 | 0.0029 | 0.0078 | 0.0022 | 0.0288 | 0.0036 |
| 200 | 8,000,000 | 20 | 0.0029 | 0.0083 | 0.0027 | 0.0295 | 0.0040 |

The cells are microseconds per site per step on the matched physics, for a fixed number of steps (`-f 0 -i STEPS` for open-Qmin and a zero cutoff for volterra FIRE). Euler cells time volterra's fused kernel `euler_step_fused_par` alone, without a residual evaluation. GPU cells include the upload and read-back. At N=100 volterra's GPU takes 0.0020 against open-Qmin's 0.0033 (ratio 1.63). Across sizes the GPU ratio ranges from 1.32 to 1.77 (N=20: 1.77, N=30: 1.64, N=50: 1.32, N=75: 1.38, N=100: 1.63, N=150: 1.61, N=200: 1.47). On the CPU, volterra's FIRE at its default of 32 threads takes 0.0072 against 0.0273 for one open-Qmin rank at N=100 (ratio 3.79). The CPU ratio varies with grid size (N=20: 3.32, N=30: 3.96, N=50: 3.52, N=75: 5.28, N=100: 3.79, N=150: 3.68, N=200: 3.57). volterra's CPU FIRE leads one open-Qmin rank at every size, N=20 included.

The library runner `run_dry_active_nematic_3d` takes 0.272 us/site/step at N=100. The runner takes 119 times the time of the fused kernel because it evaluates the mean order parameter (an eigenvalue solve per site) after every step. Euler figures in this document therefore use the fused kernel.

## GPU kernels and bandwidth

| Quantity | Mean | Samples |
| :--- | ---: | ---: |
| Achieved copy bandwidth (GB/s) | 336.4 | 4 |
| Kernel launch overhead (us) | 1.55 | 4 |
| Host-to-device upload, N=100 field, 40 MB (ms) | 3.08 | 4 |
| Bandwidth floor per iteration, no reset (ms) | 2.997 | 4 |
| Split force pair, trq2 and force (ms per launch) | 1.411 | 1 |
| Fused AoS force kernel (ms per launch) | 0.747 | 1 |
| Fused SoA force kernel (ms per launch) | 0.775 | 1 |

Copy bandwidth reaches 336 GB/s. The floor row divides 1008n bytes per iteration (the split-bookkeeping traffic taken from the kernel sources) by that bandwidth. A fused volterra iteration falls a little below the floor at 2.98 ms, including upload and read-back, because the stencil reads are partly served from L2 and fused bookkeeping moves fewer bytes. Against the split pair, the fused force kernel takes 47.1 per cent less time. The structure-of-arrays variant is 3.7 per cent slower than the array-of-structures kernel in `fire_minimize`. Uploading the 40 MB field takes 3.08 ms (6.5 per cent of the tuned run).

## CPU thread scaling

| Threads | Euler (us/site/step) | Euler speedup | FIRE to 1e-3 (s) | FIRE speedup | FIRE steps |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0082 | 1.0x | 0.3630 | 1.0x | 16 |
| 2 | 0.0043 | 1.9x | 0.2252 | 1.6x | 16 |
| 4 | 0.0023 | 3.5x | 0.1447 | 2.5x | 16 |
| 8 | 0.0018 | 4.7x | 0.1350 | 2.7x | 16 |
| 16 | 0.0023 | 3.5x | 0.1337 | 2.7x | 16 |
| 32 | 0.0023 | 3.6x | 0.1428 | 2.5x | 16 |

Euler cells time the fused kernel for 50 steps on 100^3. FIRE cells time the matched run to the `1e-3` target with `matched_tuned`. Euler gains a factor of 4.7 at 8 threads and nothing from the second hardware thread of each core. FIRE gains at most a factor of 2.7 at 16 threads. It takes 0.135 s at 8 threads, 0.134 s at 16 and 0.143 s at 32. Both kernels stream the field through memory and 16 cores share one memory system. Per step the FIRE sweep reads and writes three fields (`Q`, the velocity and the force) where the Euler sweep reads and writes `Q` alone.

## Memory and process start-up

| Code | Configuration | Peak RSS (MB) | Relative to volterra CPU | Process wall-clock (s) |
| :--- | :--- | ---: | ---: | ---: |
| volterra | CPU FIRE | 153 | 1.0x | 0.32 |
| volterra | GPU FIRE (host RSS) | 289 | 1.9x | 0.47 |
| open-Qmin | CPU, 1 rank | 448 | 2.9x | 2.37 |
| open-Qmin | GPU (host RSS) | 618 | 4.0x | 2.21 |
| Ludwig | CPU, 32 threads, lattice Boltzmann | 1095 | 7.1x | 6.88 |

| Code | Quantity | Mean (s) | Min (s) | Max (s) |
| :--- | :--- | ---: | ---: | ---: |
| volterra GPU | CUDA context and module load | 0.19 | 0.13 | 0.49 |
| open-Qmin GPU | process wall-clock minus reported time | 2.15 | 2.10 | 2.20 |
| open-Qmin CPU | process wall-clock minus reported time | 1.90 | 1.88 | 1.91 |

The memory table gives peak resident set size at N=100. volterra's CPU run needs 153 MB. open-Qmin on one CPU rank needs 448 MB (2.9x) and Ludwig 1095 MB (7.1x). The GPU rows show host memory only. volterra's process wall-clock includes initial-field generation, one warm-up and one timed run. open-Qmin spends 2.1 s on the GPU and 1.9 s on the CPU between process start and the timed region (MPI initialisation, context creation and field setup). volterra's CUDA context and module load takes 0.19 s (range 0.13 to 0.49). These start-up times lie outside the timed regions of every table above.

## Convergence at N=50

| Target | Code | Configuration | Steps | Mean (s) | Repeats |
| :--- | :--- | :--- | ---: | ---: | ---: |
| 1e-3 | open-Qmin | CPU, 1 rank | 59 | 0.119 | 3 |
| 1e-3 | open-Qmin | GPU | 57 | 0.020 | 6 |
| 1e-3 | volterra | CPU FIRE, open-Qmin constants | 58 | 0.031 | 3 |
| 1e-3 | volterra | CPU FIRE, `matched_tuned` | 22 | 0.015 | 3 |
| 1e-4 | open-Qmin | CPU, 1 rank | 1076 | 2.185 | 3 |
| 1e-4 | open-Qmin | GPU | 358 | 0.104 | 6 |
| 1e-4 | volterra | CPU FIRE, open-Qmin constants | 69 | 0.032 | 3 |
| 1e-4 | volterra | CPU FIRE, `matched_tuned` | 39 | 0.020 | 3 |
| 1e-3 | volterra | CPU Euler, `dt=0.0005` | 297 | 0.363 | 1 |

The rows compare open-Qmin's FIRE with its own constants against volterra's FIRE with open-Qmin's constants and with `matched_tuned`, on the matched physics at N=50, to two targets. One Euler run to `1e-3` is included. open-Qmin's CPU build takes 59 steps to `1e-3` and 1076 to `1e-4`. Its GPU build takes 57 and 358 from its own random field. volterra with its tuned constants takes 22 steps to `1e-3`, against 58 with open-Qmin's constants. Euler at `dt=0.0005` reaches `1e-3` in 297 steps and 0.363 s. The Euler time is 23.6 times the tuned FIRE time. Euler ran once.

## Braid analysis throughput

| Path | Golden (ns/site) | Silver (ns/site) | Speed-up against Python |
| :--- | ---: | ---: | ---: |
| volterra, native Rust | 2.9 | 3.0 | 208x |
| volterra through PyO3 | 47.8 | 47.0 | 13x |
| Python reference (`braid_tracker_v2.py`) | 612.1 | 602.5 | 1x |

| Path | Golden detection (ms) | Golden track and word (ms) | Silver detection (ms) | Silver track and word (ms) |
| :--- | ---: | ---: | ---: | ---: |
| volterra, native Rust | 3.54 | 0.011 | 3.55 | 0.012 |
| volterra through PyO3 | 57.35 | 0.040 | 56.37 | 0.050 |
| Python reference (`braid_tracker_v2.py`) | 734.52 | 0.320 | 722.95 | 0.423 |

The input is 120 frames of 100x100 grids of the golden (3-defect) and silver (4-defect) orbits, run single-threaded, identical for all three paths. The reference is `volterra-braid/oracle/braid_tracker_v2.py`, a transcription of the published `braid_tracker.py` scheme (per-cell Jacobian, flood-fill clustering, greedy tracking) with plotting and I/O removed. Each row is the mean of three runs. Native Rust detects defects at 2.9 ns/site, 208 times faster than the Python reference. Through PyO3 the speed-up is 13 times, because each 10,000-element grid is copied to a Python list per call. Braid words from the PyO3 path and the Python reference match for both configurations. Tracking and word extraction take under a millisecond in every path.

## Ludwig

| Code | Configuration | us/site/step | Peak RSS (MB) |
| :--- | :--- | ---: | ---: |
| Ludwig (lattice Boltzmann, D3Q19) | CPU, 32 threads | 0.2254 | 1095 |
| Ludwig (lattice Boltzmann, D3Q19) | CPU, 1 thread | 1.3575 | 1097 |
| volterra (fused Euler) | CPU, all threads | 0.0023 | n/a |

The Ludwig source is release 0.24.0 (`78d83c51`). The existing `src/Ludwig.exe` is used as built (MPI and OpenMP, D3Q19, `-O3 -march=native`). `run_all.sh` does not rebuild it. `bench/ludwig.sh` writes its input: `lc_blue_phase` free energy on 100^3 with a random initial `Q`, hydrodynamics on, one MPI rank, 20 steps. The time is Ludwig's own `Time step loop` total. Ludwig advances a lattice Boltzmann fluid together with `Q` and volterra's dry Euler step has no flow. The table therefore compares time per step between codes with different physics. Ludwig takes 0.225 us/site/step on 32 threads and 1.357 on one. At N=100 Ludwig's step takes 98.6 times as long as volterra's fused Euler step and 31.3 times as long as its CPU FIRE step.

## Active nematics against Ludwig and Dedalus

This section compares volterra's 3D active nematic runners with Ludwig 0.24.0 and Dedalus 3.0.4. The runners are `run_wet_active_nematic_3d` (Beris–Edwards with a Stokes flow) and `run_dry_active_nematic_3d` in `volterra-fd/src/runner_3d.rs`. `bench/active/run_active.py` drives all three codes from the same initial field and `bench/run_all.sh --section active` reproduces every number here. The section ran on its own and took 80 minutes. Its raw log is `bench/results/raw/active.log` and its tables come from `bench/results/csv/active_*.csv`.

### Comparators

Ludwig is the Edinburgh group's lattice Boltzmann code (D3Q19 for the fluid and finite differences for `Q`) and the most used open code for 3D active nematics. The section runs the existing build named by `LUDWIG_EXE` (the same binary as the Ludwig section) as one MPI rank with 8 OpenMP threads from inputs written by `bench/active/active_lib.py`. Ludwig starts from an arbitrary `Q` through its restart path: the script writes `q`, `dist`, `rho` and `vel` files for a fluid at rest and sets `N_start`.

Dedalus is a spectral PDE framework used for continuum active nematic models. `bench/active/dedalus_active.py` solves two models in it on a Fourier basis with 3/2 dealiasing and the IMEX scheme RK443. One is volterra's own set of equations. The other is Beris–Edwards in the form Ludwig solves, taken to the Stokes limit. `bench/active/setup_dedalus.sh` builds Dedalus from source against the system FFTW and Open MPI. It runs serially at 0.2 to 0.7 s a step on 16^3 to 32^3. The 3D turbulence runs were out of its reach for that reason and Dedalus enters the deterministic tests alone.

A brief search found no further open 3D code for this model. The hybrid lattice Boltzmann codes behind most 3D active turbulence papers stay with their authors. The Kos–Ravnik release on Zenodo is 2D. The OpenFPM solver of Singh et al. (Physics of Fluids, 2023) solves Ericksen–Leslie in place of a `Q` tensor and needs an OpenFPM build of several hours, which ruled it out.

### Equations and model differences

All three codes evolve `Q = q (n n - I/3)` by `dQ/dt = -u_j d_j Q + S(W, Q) + Gamma H` with `H = kappa lap Q - a Q - 2c tr(Q^2) Q - 3b (Q^2 - tr(Q^2) I/3)`. Units are Ludwig's lattice units: grid spacing 1, time step 1 and density 1. The models differ in three places.

1. Corotation. Ludwig uses `S = (xi D + Omega)(Q + I/3) + (Q + I/3)(xi D - Omega) - 2 xi (Q + I/3) tr(Q W)`. volterra uses `S = xi (D Q + Q D) - 2 xi Q tr(Q D) + Omega Q - Q Omega` and has no `(2 xi/3) D` term. For a director along `x` the resulting alignment parameter is `xi/3` in volterra and `xi (q + 2)/(3q)` in Ludwig. At `xi = 0.7` and `q = 0.5` these are 0.23 and 1.17. The two forms coincide at `xi = 0`.
2. Stress. volterra's flow is driven by the active stress `-zeta Q` alone. Ludwig adds the passive Beris–Edwards stress: the `xi` terms, the antisymmetric `Q H - H Q` and the Ericksen term. A distorted texture therefore drives a backflow in Ludwig and none in volterra. In the linear theory below the backflow adds `kappa k^2 q^2 (1 + lambda)^2/(2 eta)` to the director relaxation rate.
3. Flow solver. volterra solves steady Stokes spectrally at every step. Ludwig's lattice Boltzmann fluid has inertia (density 1) and a sound speed of `1/sqrt(3)`. Every run here has a Mach number under 0.02 and a Reynolds number under 0.05 on the active length. The linear theory used for Ludwig includes the inertia. It slows the longest bend mode of the dispersion test (`k = 0.025`) by 29 per cent at `xi = 0` and 42 per cent at `xi = 0.7`. From `k = 0.1` up it changes each rate by less than 6 per cent.

volterra's molecular field also uses `a_landau - zeta/2` in place of `a`. Its activity thus shifts the bulk free energy. The mapping raises `a_landau` by `zeta/2` to make the bulk identical. The numerics differ as well. volterra uses second-order central differences, forward Euler and a spectral Stokes solve with the finite-difference wavenumber `sin(k dx)/dx`. Ludwig uses its 7-point stencil for `Q` and lattice Boltzmann for the fluid. Dedalus is spectral in space and third order in time.

| Quantity | volterra (`ActiveNematicParams3D`) | Ludwig input | Dedalus script | Deterministic tests | Turbulence |
| :--- | :--- | :--- | :--- | ---: | ---: |
| Grid spacing | `dx` | lattice, 1 | `dx` | 1 (see each test) | 1 |
| Elastic constant | `k_r` | `lc_kappa0 = lc_kappa1` | `kappa` | 0.04 | 0.02 |
| Bulk constants | `a_landau = A0 (1 - gamma/3) + zeta/2`, `b_landau = -A0 gamma/3`, `c_landau = A0 gamma/2` | `lc_a0 = A0`, `lc_gamma = gamma` | `a`, `b`, `c` without the `zeta/2` | `A0 = 0.02`, `gamma = 3` | `A0 = 0.1`, `gamma = 3` |
| Equilibrium order | `q = 0.5` | `lc_q_init_amplitude = 2q/3` | `q = 0.5` | 0.5 | 0.5 |
| Rotational diffusion | `gamma_r` | `lc_Gamma` | `Gamma` | 0.3375 | 0.3375 |
| Flow alignment | `lambda` | `lc_xi` | `xi` | 0 and 0.7 | 0 |
| Viscosity | `eta` | `viscosity` (density 1) | `eta` | 1.3333 | 1.3333 |
| Activity, `sigma = -zeta Q` | `zeta_eff` | `lc_active_zeta1` | `zeta` | 0, 0.0025, 0.01 | 0.01 |
| Noise | `noise_amp = 0` | `isothermal_fluctuations off` | none | | |

`zeta > 0` is extensile in all three codes under one sign convention: active stress `sigma = -zeta Q` and force `div sigma`. Ludwig's refined runs put a grid spacing `h` and time step `s` on its unit lattice as `kappa' = kappa/h^2`, `Gamma' = s Gamma` and `eta' = eta/s`. `A0` and `zeta` keep their values.

### Linear stability

| Set | volterra against its discrete theory, median | worst | volterra against continuum theory, median | worst | Dedalus against continuum theory, median | Ludwig against Beris–Edwards with inertia, median | worst | volterra model against Beris–Edwards (theory), median |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| passive | under 1e-5 | under 1e-5 | 0.37% | 1.2% | under 1e-5 | 0.47% | 1.4% | 22% |
| active_xi0 | under 1e-5 | under 1e-5 | 1.2% | 3.2% | 0.0051% | 2.2% | 25% | 29% |
| active_xi07 | under 1e-5 | under 1e-5 | 1.4% | 3.3% | 0.0064% | 1.8% | 15% | 61% |

The initial field is a uniform director along `x` plus sixteen cosines of amplitude `1e-6` in `Q_xy` along `x`. The box is 256x4x4 and the wavenumbers are `k = 2 pi m/256` for `m = 1..16`. Each code runs 4000 time units. A least-squares fit of `ln |Q_xy(k)|` over `1500 <= t <= 4000` gives the growth rate of each mode. volterra and Ludwig take `dt = 1` and Dedalus `dt = 4`. Each theory value is the largest eigenvalue of the linearised equations that has the mode in it. volterra's model enters twice: in the continuum, and with volterra's central-difference symbols and Euler step (its discrete theory). Beris–Edwards enters with and without fluid inertia. The medians leave out modes whose rate lies within `2e-5` of zero, where a relative error means little. The full table below gives rates in units of `1e-4` per time unit.

volterra's measured rates match its discrete linear theory to the six digits the CSV records (median relative difference under 1e-5 at `xi = 0.7` and under 1e-5 at `xi = 0`). Its Stokes solve, corotation and Euler step do what its stated equations say. Against the continuum theory of the same model its median error is 1.4%. The worst case is 3.3% at the largest wavenumber, from second-order truncation at `k dx` up to 0.39. Dedalus matches the continuum theory to 0.0064%. Ludwig follows Beris–Edwards with inertia to a median 1.8% at `xi = 0.7` and 2.2% at `xi = 0`. Its largest departures sit at the longest mode, still settling from a fluid started at rest, and next to the neutral wavenumber.

The gap between volterra and Ludwig in this test comes from the models. With `xi = 0.7` volterra's longest bend mode grows at 0.57 in units of `1e-3`. Beris–Edwards in the Stokes limit gives 1.0 for the same mode because volterra has no `(2 xi/3) D` corotation term. Without backflow volterra also damps short modes more weakly. Its neutral wavenumber at `xi = 0.7` is 0.21 against Ludwig's 0.18. The median gap between the two models' theories is 61% at `xi = 0.7` and 29% at `xi = 0`. In the passive set (`zeta = 0`) volterra's wet runner has no flow at all. Its director decays at `Gamma kappa k^2`. Beris–Edwards adds `kappa k^2 q^2/(2 eta)` through the backflow, and volterra's rate is 22% below it.

| Set | k | volterra model, theory | volterra | Dedalus (volterra model) | Beris–Edwards with inertia, theory | Ludwig |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| passive | 0.025 | -0.081 | -0.081 | -0.081 | -0.104 | -0.101 |
| passive | 0.049 | -0.325 | -0.325 | -0.325 | -0.417 | -0.417 |
| passive | 0.074 | -0.732 | -0.732 | -0.732 | -0.938 | -0.938 |
| passive | 0.098 | -1.301 | -1.300 | -1.301 | -1.667 | -1.669 |
| passive | 0.123 | -2.033 | -2.031 | -2.033 | -2.605 | -2.609 |
| passive | 0.147 | -2.928 | -2.923 | -2.928 | -3.752 | -3.760 |
| passive | 0.172 | -3.985 | -3.976 | -3.985 | -5.106 | -5.121 |
| passive | 0.196 | -5.205 | -5.189 | -5.205 | -6.669 | -6.695 |
| passive | 0.221 | -6.587 | -6.563 | -6.587 | -8.441 | -8.481 |
| passive | 0.245 | -8.132 | -8.095 | -8.132 | -10.421 | -10.481 |
| passive | 0.270 | -9.840 | -9.785 | -9.840 | -12.609 | -12.697 |
| passive | 0.295 | -11.711 | -11.633 | -11.711 | -15.006 | -15.129 |
| passive | 0.319 | -13.744 | -13.637 | -13.744 | -17.611 | -17.779 |
| passive | 0.344 | -15.939 | -15.796 | -15.939 | -20.425 | -20.647 |
| passive | 0.368 | -18.298 | -18.108 | -18.298 | -23.447 | -23.736 |
| passive | 0.393 | -20.819 | -20.574 | -20.819 | -26.678 | -27.046 |
| active_xi0 | 0.025 | 4.606 | 4.605 | 4.607 | 3.242 | 3.138 |
| active_xi0 | 0.049 | 4.362 | 4.361 | 4.363 | 3.787 | 3.796 |
| active_xi0 | 0.074 | 3.956 | 3.955 | 3.956 | 3.543 | 3.564 |
| active_xi0 | 0.098 | 3.386 | 3.387 | 3.387 | 2.929 | 2.965 |
| active_xi0 | 0.123 | 2.655 | 2.657 | 2.655 | 2.048 | 2.103 |
| active_xi0 | 0.147 | 1.760 | 1.765 | 1.760 | 0.934 | 1.010 |
| active_xi0 | 0.172 | 0.703 | 0.713 | 0.703 | -0.400 | -0.302 |
| active_xi0 | 0.196 | -0.517 | -0.500 | -0.517 | -1.950 | -1.828 |
| active_xi0 | 0.221 | -1.900 | -1.873 | -1.900 | -3.713 | -3.567 |
| active_xi0 | 0.245 | -3.445 | -3.405 | -3.445 | -5.686 | -5.519 |
| active_xi0 | 0.270 | -5.152 | -5.094 | -5.153 | -7.870 | -7.683 |
| active_xi0 | 0.295 | -7.023 | -6.941 | -7.023 | -10.263 | -10.060 |
| active_xi0 | 0.319 | -9.056 | -8.944 | -9.056 | -12.865 | -12.653 |
| active_xi0 | 0.344 | -11.252 | -11.102 | -11.252 | -15.677 | -15.461 |
| active_xi0 | 0.368 | -13.610 | -13.413 | -13.611 | -18.697 | -18.486 |
| active_xi0 | 0.393 | -16.131 | -15.877 | -16.132 | -21.926 | -21.729 |
| active_xi07 | 0.025 | 5.700 | 5.698 | 5.700 | 5.768 | 5.705 |
| active_xi07 | 0.049 | 5.456 | 5.455 | 5.456 | 7.554 | 7.572 |
| active_xi07 | 0.074 | 5.049 | 5.049 | 5.050 | 7.595 | 7.637 |
| active_xi07 | 0.098 | 4.480 | 4.480 | 4.481 | 6.737 | 6.808 |
| active_xi07 | 0.123 | 3.748 | 3.750 | 3.749 | 5.280 | 5.380 |
| active_xi07 | 0.147 | 2.854 | 2.859 | 2.854 | 3.339 | 3.464 |
| active_xi07 | 0.172 | 1.797 | 1.806 | 1.797 | 0.963 | 1.105 |
| active_xi07 | 0.196 | 0.577 | 0.593 | 0.577 | -1.823 | -1.679 |
| active_xi07 | 0.221 | -0.806 | -0.779 | -0.806 | -5.008 | -4.885 |
| active_xi07 | 0.245 | -2.351 | -2.310 | -2.351 | -8.586 | -8.514 |
| active_xi07 | 0.270 | -4.059 | -4.000 | -4.059 | -12.550 | -12.569 |
| active_xi07 | 0.295 | -5.929 | -5.846 | -5.929 | -16.901 | -17.058 |
| active_xi07 | 0.319 | -7.962 | -7.849 | -7.963 | -21.635 | -21.990 |
| active_xi07 | 0.344 | -10.158 | -10.007 | -10.159 | -26.752 | -27.373 |
| active_xi07 | 0.368 | -12.516 | -12.318 | -12.517 | -32.251 | -33.220 |
| active_xi07 | 0.393 | -15.037 | -14.782 | -15.038 | -38.132 | -39.530 |

### Field agreement from a smooth initial field

| Set | Code | n | dx | Reference | Rel. L2 error of Q(T) - Q(0) | Order | Rel. L2 error of u(T) | Order |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| active | dedalus_volterra | 24 | 0.667 | dedalus_volterra n=32 | 2.73e-06 | n/a | 1.22e-12 | n/a |
| active | dedalus_be | 16 | 1.000 | dedalus_be n=24 | 0.000911 | n/a | 2.23e-07 | n/a |
| active | volterra | 16 | 1.000 | dedalus_volterra n=32 | 0.017 | n/a | 0.032 | n/a |
| active | volterra | 32 | 0.500 | dedalus_volterra n=32 | 0.00419 | 2.01 | 0.00824 | 1.96 |
| active | volterra | 64 | 0.250 | dedalus_volterra n=32 | 0.00119 | 1.82 | 0.00244 | 1.76 |
| active | ludwig | 16 | 1.000 | dedalus_be n=24 | 0.023 | n/a | 0.163 | n/a |
| active | ludwig | 32 | 0.500 | dedalus_be n=24 | 0.257 | -3.47 | 5.102 | -4.97 |
| active | ludwig | 64 | 0.250 | dedalus_be n=24 | n/a | n/a | n/a | n/a |
| passive | dedalus_volterra | 24 | 0.667 | dedalus_volterra n=32 | 2.77e-06 | n/a | n/a | n/a |
| passive | dedalus_be | 16 | 1.000 | dedalus_be n=24 | 0.000798 | n/a | 4.69e-07 | n/a |
| passive | volterra | 16 | 1.000 | dedalus_volterra n=32 | 0.015 | n/a | n/a | n/a |
| passive | volterra | 32 | 0.500 | dedalus_volterra n=32 | 0.00347 | 2.07 | n/a | n/a |
| passive | volterra | 64 | 0.250 | dedalus_volterra n=32 | 0.000762 | 2.19 | n/a | n/a |
| passive | ludwig | 16 | 1.000 | dedalus_be n=24 | 0.015 | n/a | 0.113 | n/a |
| passive | ludwig | 32 | 0.500 | dedalus_be n=24 | 0.00606 | 1.32 | 0.122 | -0.11 |
| passive | ludwig | 64 | 0.250 | dedalus_be n=24 | n/a | n/a | n/a | n/a |

The initial field is a smooth director field without defects on a 16^3 box (`ic_smooth` in `bench/active/active_lib.py`). Every resolution samples the same continuum field. Each code runs to `T = 200` with `xi = 0.7` in two sets: active (`zeta = 0.01`) and passive (`zeta = 0`). volterra takes `dt = 0.1` and its time error stays far below its space error. The error is the relative L2 norm of the difference in the change `Q(T) - Q(0)` and in `u(T)`. Both fields are resampled spectrally onto the coarser of the two grids. volterra is measured against Dedalus solving volterra's equations and Ludwig against Dedalus solving Beris–Edwards. Each code thus meets the model it solves. The Dedalus rows give the reference's own resolution error. "Order" is the observed order between a grid and the one at half its spacing.

volterra's active error falls from 0.017 at `dx = 1` to 0.00419 at `dx = 0.5` and 0.00119 at `dx = 0.25`. The observed orders are 2.01 and 1.82. Its velocity error falls from 0.032 to 0.00244. Both are second order like its stencils. The passive set shows the same orders. In the passive set the wet and dry runners agree to 1e-14 (the log line `volterra wet against dry`) and the wet runner's flow is exactly zero. volterra's dry runner is its wet runner without a flow. Both solve the Dedalus reference's equations at `zeta = 0`.

Ludwig at its native `dx = 1` has an error of 0.023 in `Q`, near volterra's 0.017 at the same spacing. Its velocity differs from Beris–Edwards in the Stokes limit by 0.163. In the passive set the difference is 0.113 at `dx = 1` and 0.122 at `dx = 0.5`. It does not fall with the grid spacing and less than one per cent of it is compressible. This comparison could not trace it further than a difference between Ludwig's discrete stress and the continuum one. The passive `Q` error falls from 0.015 to 0.00606.

Refining Ludwig further failed. In the active set at `dx = 0.5` (lattice `kappa' = 0.16`) Ludwig grows a flow of its own after about 100 time units. By `T = 200` it reaches 15 times the physical speed and the `Q` error is 0.257. Side runs at the same spacing with `xi = 0` or `zeta = 0` stay bounded. At `dx = 0.25` the explicit `Q` update needs `s <= 0.58`. Both sets diverged to non-finite values with `s = 0.5`.

### Active turbulence

| Statistic | volterra 32^3 | ludwig 32^3 | volterra 48^3 | ludwig 48^3 | volterra against Ludwig, 32^3 | volterra against Ludwig, 48^3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Line length per volume | 0.5054 ± 0.02 | 0.4204 ± 0.03 | 0.4725 ± 0.009 | 0.4533 ± 0.005 | +20% ± 10% | +4% ± 2% |
| rms speed | 0.004661 ± 0.0001 | 0.004541 ± 0.0003 | 0.006268 ± 0.0001 | 0.006178 ± 0.0002 | +3% ± 7% | +1% ± 4% |
| Q correlation length | 6.63 ± 0.08 | 7.12 ± 0.2 | 7.76 ± 0.1 | 8.73 ± 0.1 | -7% ± 3% | -11% ± 2% |
| u correlation length | 9.68 ± 0.2 | 10 ± 0.3 | 13.7 ± 0.2 | 13.6 ± 0.2 | -4% ± 4% | +1% ± 2% |
| Spectral centroid of E(k) | 0.219 ± 0.002 | 0.215 ± 0.003 | 0.157 ± 0.002 | 0.162 ± 0.003 | +2% ± 1% | -3% ± 2% |
| Mean S | 0.456 ± 0.002 | 0.463 ± 0.003 | 0.462 ± 0.001 | 0.464 ± 0.0007 | -1% ± 1% | -0% ± 0% |

These runs start from smoothed random director fields with a different seed for each run, at `zeta = 0.01`, `xi = 0`, `A0 = 0.1` and `kappa = 0.02`. At `xi = 0` the two corotation forms coincide and Ludwig's passive stress is the remaining model difference. Each code ran two independent starts on 32^3 for 24000 time units. One start per code on 48^3 for 16000 time units checks the box size. Statistics are sampled every 400 time units after a burn-in of 4000. Each error bar is the larger of the spread between seeds and the block-average error over five time windows. Line length per volume counts the plaquettes around which the director reverses on transport. It multiplies that count by the spacing and divides by 1.5, the mean number of plaquettes a randomly oriented line crosses per unit length. Correlation lengths are where the radially averaged correlation of `Q - <Q>` and of `u` falls to `1/e`. The spectral centroid is that of the shell-summed kinetic energy spectrum `E(k)`. `bench/results/csv/active_spectra.csv` lists the normalised spectra.

On 32^3 volterra's line length per volume differs from Ludwig's by +20 per cent, its `Q` correlation length by -7 per cent and its rms speed by +3 per cent. On 48^3 the line density gap is +4 per cent and the `Q` correlation length gap -11 per cent. The 48^3 rows come from one start per code and their error bars from time windows alone. They understate the spread between starts that the 32^3 rows show. Both gaps point the way the linear theory does: without backflow volterra damps short wavelengths more weakly, keeps more line and orders over shorter distances. The rms speed, velocity correlation length, spectral centroid and mean order parameter agree within the error bars on both grids.

In both codes 81 to 94 per cent of the kinetic energy sits in the lowest shell. The velocity statistics therefore measure the box as much as the flow. volterra's velocity spectrum is two to three times Ludwig's in the shells next to the grid's Nyquist wavenumber, at an energy fraction near `1e-7`. The cause is the divisor `eta sin^2(k dx)/dx^2` in its Stokes solve. That divisor tends to zero at the Nyquist wavenumber, and grid-scale forcing then drives a grid-scale flow as strongly as the longest mode does.

### Wall time per simulated time unit

| Part | Code | Grid | dt | Threads | ms per time unit | Note |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| dispersion | volterra | 256x4x4 | 1.000 | 8 | 2.738 | mean of 3 runs |
| dispersion | ludwig | 256x4x4 | 1.000 | 8 | 4.153 | mean of 3 runs |
| dispersion | dedalus | 256x4x4 | 4.000 | 1 | 22.464 | volterra model, RK443; mean of 3 runs |
| fields_active | dedalus | 24^3 | 1.000 | 1 | 182.406 | volterra model, RK443 |
| fields_active | dedalus | 32^3 | 1.000 | 1 | 513.676 | volterra model, RK443 |
| fields_active | dedalus | 16^3 | 1.000 | 1 | 339.742 | be model, RK443 |
| fields_active | dedalus | 24^3 | 1.000 | 1 | 601.987 | be model, RK443 |
| fields_active | volterra | 16^3 | 0.100 | 8 | 19.709 |  |
| fields_active | volterra | 32^3 | 0.100 | 8 | 165.488 |  |
| fields_active | volterra | 64^3 | 0.100 | 8 | 1749.270 |  |
| fields_active | ludwig | 16^3 | 1.000 | 8 | 1.620 |  |
| fields_active | ludwig | 32^3 | 1.000 | 8 | 8.480 |  |
| fields_passive | dedalus | 24^3 | 1.000 | 1 | 138.235 | volterra model, RK443 |
| fields_passive | dedalus | 32^3 | 1.000 | 1 | 675.445 | volterra model, RK443 |
| fields_passive | dedalus | 16^3 | 1.000 | 1 | 352.363 | be model, RK443 |
| fields_passive | dedalus | 24^3 | 1.000 | 1 | 426.479 | be model, RK443 |
| fields_passive | volterra | 16^3 | 0.100 | 8 | 11.362 | dry runner |
| fields_passive | volterra | 16^3 | 0.100 | 8 | 18.279 |  |
| fields_passive | volterra | 32^3 | 0.100 | 8 | 100.686 | dry runner |
| fields_passive | volterra | 32^3 | 0.100 | 8 | 149.856 |  |
| fields_passive | volterra | 64^3 | 0.100 | 8 | 682.116 | dry runner |
| fields_passive | volterra | 64^3 | 0.100 | 8 | 1256.720 |  |
| fields_passive | ludwig | 16^3 | 1.000 | 8 | 1.180 |  |
| fields_passive | ludwig | 32^3 | 1.000 | 8 | 7.220 |  |
| turbulence | volterra | 32^3 | 1.000 | 8 | 16.372 | mean of 2 runs |
| turbulence | ludwig | 32^3 | 1.000 | 8 | 8.516 | mean of 2 runs |
| turbulence | volterra | 48^3 | 1.000 | 8 | 64.122 |  |
| turbulence | ludwig | 48^3 | 1.000 | 8 | 34.948 |  |

Each time is the code's own measure per simulated time unit. For volterra it is the wall time inside the runner (`WALL_S` from `volterra-fd/examples/active_compare.rs`, snapshot writes included). For Ludwig it is the `Time step loop` total and for Dedalus the time-stepping loop. volterra's wet runner is serial. Its Stokes FFT, advection, corotation and molecular field run on one thread whatever `RAYON_NUM_THREADS` says. After every step it also computes the mean order parameter by an eigenvalue solve at each site. Ludwig ran on 8 OpenMP threads. On 32^3 turbulence volterra takes 16.372 ms per time unit at `dt = 1` against Ludwig's 8.516 ms. On 48^3 the ratio is 64.122 ms against 34.948 ms. Ludwig is about twice as fast per time unit on both grids at equal `dt`. volterra's explicit diffusion bound `2 dx^2/(12 Gamma kappa)` is 25 at the turbulence constants and Ludwig's lattice fixes `dt = 1`. This comparison did not measure volterra's accuracy at larger steps. In the field test volterra at `dx = 0.5` reaches a `Q` error of 0.00419 against its model and Ludwig at `dx = 1` an error of 0.023 against its own. volterra spends 165.488 ms per time unit there and Ludwig 1.620 ms. volterra's step of `dt = 0.1` in that test keeps its time error negligible and is ten times smaller than Ludwig's.

## History

The numbers below are superseded by this run. They live in the git history of this file before the commit that replaced it.

- First revision (August 2026). volterra had no minimiser and its Euler integrator never reached the target. The comparison was conceded.
- Second pass. FIRE was added on CPU and CUDA and the residual metric and initial condition were corrected. On non-matched physics volterra took 0.070 s against open-Qmin's 0.198 s to the literal target and 0.128 s at the scale-matched target (1.5 times).
- Third pass. volterra's FIRE constants were tuned and open-Qmin's left at its defaults. The margin was 2.96 times (0.067 s against 0.198 s) and 5.0 times to the literal target.
- Fourth pass. The cubic bulk term made the physics matched. With open-Qmin tuned and volterra's constants stale, open-Qmin led by 1.13 times (0.0641 s against 0.0725 s). With both retuned the two were level (0.0617 s against 0.0641 s) and open-Qmin's CPU led by 1.15 times.
- Fifth pass. FIRE bookkeeping was fused on GPU and CPU. The ratios were 1.35 times on the GPU (0.0471 s against 0.0638 s) and 2.48 times on the CPU (0.1911 s at 16 threads against 0.4748 s).
- Sixth pass (volterra at `098a5ac`). The first run of `bench/run_all.sh`. The CPU ratio was 2.53 (0.1896 s at 16 threads against 0.4790 s) and one open-Qmin rank was faster than volterra's CPU FIRE at N=20.
- CPU kernels. After the sixth pass the CPU FIRE iteration and the fused Euler step became single sweeps over cache-blocked slabs (`f1b53f3`). The physics, the FIRE decisions and the step counts are unchanged. Converged fields agree with the earlier code to 4e-16.
- Earlier sections now dropped. A per-step comparison of volterra's CPU Euler with an open-Qmin CUDA build for compute capability 8.9 (1.5 to 3.2 times). An Euler residual floor of 0.004 under a different metric. A large-N table of single-threaded open-Qmin timings.

Against the sixth pass this run reproduces the GPU ratio (1.33). Between the two runs the CPU kernels changed. The tuned CPU ratio moves from 2.53 to 3.57 and the ratio with open-Qmin's own constants from 2.67 to 3.67. Neither run swept MPI ranks.
