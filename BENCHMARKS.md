# Performance benchmarks

This document compares volterra's passive Landau–de Gennes relaxation on a 3D periodic grid with open-Qmin (CPU and CUDA) and Ludwig, and times volterra's braid analysis against its Python reference. Every number comes from one run of `bench/run_all.sh` on 2026-12-06. volterra is at `098a5ac` (base `25a87eb`) and open-Qmin at `eb46e1b` on the local branch `benchmark/fire-tuning-cli`. Machine: AMD Ryzen 9 8940HX with Radeon Graphics (32 threads, 16 cores), 30 GiB RAM, NVIDIA GeForce RTX 5060 Laptop GPU (8151 MiB, compute capability 12.0, driver 620.73.04), CUDA toolkit 13.3, Fedora release 44 (Forty Four), Linux 7.3.6-200.fc44.x86_64, rustc 1.98.1 (volterra-cuda: rustc 1.99.1), Open MPI 5.0.9. To reproduce, run `bench/run_all.sh`. The run took 13 minutes.

The desktop on this machine drives a 4K monitor at 240 Hz from the same GPU that runs the CUDA rows. This adds noise to every GPU timing. Before each GPU timing the script checks with `nvidia-smi --query-compute-apps` that no other compute process occupies the device. All 80 checks in this run found it free. The CPU rows waited for the one-minute load average to fall under 3.

## Method

- Physics. Landau–de Gennes free energy on a 100^3 periodic cubic grid (1,000,000 sites), one elastic constant, no activity, no flow. volterra's constants are open-Qmin's own defaults under the mapping `a_landau = 2a`, `b_landau = b`, `c_landau = 2c`, `k_r = L1`. They are `a_landau = -0.344`, `b_landau = -2.12`, `c_landau = 3.46` and `k_r = 4.64`. The timestep is `dt = 0.0005` and the uniaxial equilibrium is `S0 = 0.5866`.
- Initial condition. A fully random director field at magnitude `S0` on both sides. The two codes use different random number generators and start from different random fields.
- Target. Both codes stop when `sqrt(sum_i |f_i|^2) / N` reaches `1e-3`. The residual is open-Qmin's own quantity and volterra evaluates the same formula (`volterra_fd::fire::force_max_metric`).
- FIRE constants. "Defaults" are open-Qmin's own (`deltaTInc=1.1, alphaDec=0.9, nMin=4`) on both sides. "Tuned" are the constants that earlier sweeps found by one procedure on each side: `deltaTInc=2.0, alphaDec=0.99, nMin=0` for open-Qmin and `deltaTInc=2.5, alphaDec=0.7, nMin=0` for volterra (`FireParams::matched_tuned`). This run does not repeat the sweeps. open-Qmin takes the tuned constants through the flags `--fireDeltaTInc`, `--fireAlphaDec` and `--fireNMin` of a local, benchmark-only patch.
- What the time covers. open-Qmin reports its `minimization` profiler time. The timer starts at the first force evaluation. On the GPU that covers the host-to-device copy of the initial field. The timer excludes process start-up, MPI initialisation, CUDA context creation and initial-field generation. For volterra on the GPU the timer wraps `Device::fire_minimize`. That call performs the host-to-device upload, every iteration and the read-back of the field. The timer excludes `Device::new` (context and module load) and one untimed warm-up. For volterra on the CPU the timer wraps `fire_minimize_3d_par`. That call clones the initial field and evaluates the first force. The timer excludes initial-field generation and one untimed warm-up. Process start-up appears in the memory section.
- Repeats. Rows have six timed repeats on the GPU and three on the CPU. Tables report the mean and add minimum and maximum columns where listed.
- Correctness. Before timing, `volterra-cuda` compares the GPU minimiser with the CPU one (N=8 to full convergence, N=100 at the target, for every preset it times) and exits without timing if a check fails. All 6 comparisons in this run passed, the largest difference in `Q` being 4.7e-16.
- Builds. open-Qmin runs from `build-cuda` of its checkout (`-DCMAKE_CUDA_ARCHITECTURES=120a`, g++-15) on the GPU, and from a CPU-only build of the same checkout (`-DDISABLE_CUDA=ON`, Release) on the CPU. volterra's CPU code is the stable workspace in release mode. volterra's GPU code is `volterra-cuda`, built with cargo-oxide for the device's architecture.

## Matched-physics relaxation against open-Qmin

| Code | Configuration | FIRE constants | Steps | Mean (s) | Min (s) | Max (s) | Repeats |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| open-Qmin | GPU | `deltaTInc=2.0, alphaDec=0.99, nMin=0` | 15 | 0.0650 | 0.0644 | 0.0662 | 6 |
| volterra | GPU, fused bookkeeping | `deltaTInc=2.5, alphaDec=0.7, nMin=0` | 16 | 0.0485 | 0.0473 | 0.0503 | 6 |
| volterra | GPU, split bookkeeping | `deltaTInc=2.5, alphaDec=0.7, nMin=0` | 16 | 0.0607 | 0.0592 | 0.0620 | 6 |
| open-Qmin | CPU, 1 rank | `deltaTInc=2.0, alphaDec=0.99, nMin=0` | 17 | 0.4790 | 0.4747 | 0.4831 | 3 |
| volterra | CPU, 32 threads | `deltaTInc=2.5, alphaDec=0.7, nMin=0` | 16 | 0.2140 | 0.2110 | 0.2155 | 3 |
| volterra | CPU, 16 threads | `deltaTInc=2.5, alphaDec=0.7, nMin=0` | 16 | 0.1896 | 0.1877 | 0.1908 | 3 |
| volterra | CPU, 1 thread | `deltaTInc=2.5, alphaDec=0.7, nMin=0` | 16 | 0.4576 | 0.4559 | 0.4585 | 3 |

With tuned constants on both sides, volterra's GPU minimiser reaches the target in 0.0485 s against open-Qmin's 0.0650 s (ratio 1.34). The step counts are 15 for open-Qmin and 16 for volterra. On the CPU volterra takes 0.1896 s at 16 threads against 0.4790 s for one open-Qmin rank (ratio 2.53). With one thread volterra takes 0.4576 s (ratio 1.05). Thirty-two threads (0.2140 s) are slower than sixteen. The split-bookkeeping row is the same minimiser with five bookkeeping kernels where the fused path has two. Fusing them cuts the GPU time by 22.6 per cent. Both paths take the same steps and their converged fields differ by 8.327e-17.

| Code | Configuration | FIRE constants | Steps | Mean (s) | Min (s) | Max (s) | Repeats |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| open-Qmin | GPU | `deltaTInc=1.1, alphaDec=0.9, nMin=4` | 55 | 0.1955 | 0.1905 | 0.1991 | 6 |
| volterra | GPU | `deltaTInc=1.1, alphaDec=0.9, nMin=4` | 56 | 0.1266 | 0.1185 | 0.1537 | 6 |
| open-Qmin | CPU, 1 rank | `deltaTInc=1.1, alphaDec=0.9, nMin=4` | 54 | 1.4992 | 1.4685 | 1.5533 | 3 |
| volterra | CPU, 16 threads | `deltaTInc=1.1, alphaDec=0.9, nMin=4` | 56 | 0.5612 | 0.5544 | 0.5648 | 3 |
| volterra | CPU, 1 thread | `deltaTInc=1.1, alphaDec=0.9, nMin=4` | 56 | 1.4134 | 1.3963 | 1.4380 | 3 |

With open-Qmin's own FIRE constants on both sides the ratios are 1.54 on the GPU (0.1266 s against 0.1955 s) and 2.67 on the CPU at 16 threads (0.5612 s against 1.4992 s). The one-thread ratio is 1.06 (1.4134 s). Step counts are 55 and 56 on the GPU, and 54 and 56 on the CPU. Tuning shortens each of the four runs by a factor of 2.6 to 3.1.

The MPI rank sweep did not run. Every `mpirun` launch of open-Qmin hung while the ranks opened a connection to the PMIx server over the machine's Ethernet address, a connection that times out inside the environment that ran this benchmark. `run_all.sh` probes `mpirun` first, skips the rank rows when the probe fails, and runs them where it works. The one-rank rows above are the open-Qmin CPU figures.

## Per-step throughput by grid size

| N | Sites | Steps | volterra CPU Euler | volterra CPU FIRE | volterra GPU FIRE | open-Qmin CPU FIRE | open-Qmin GPU FIRE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 8,000 | 1000 | 0.0128 | 0.0315 | 0.0043 | 0.0155 | 0.0075 |
| 30 | 27,000 | 1000 | 0.0055 | 0.0148 | 0.0022 | 0.0157 | 0.0037 |
| 50 | 125,000 | 500 | 0.0028 | 0.0075 | 0.0018 | 0.0170 | 0.0023 |
| 75 | 421,875 | 200 | 0.0021 | 0.0069 | 0.0020 | 0.0239 | 0.0028 |
| 100 | 1,000,000 | 100 | 0.0069 | 0.0095 | 0.0021 | 0.0271 | 0.0034 |
| 150 | 3,375,000 | 40 | 0.0070 | 0.0125 | 0.0024 | 0.0285 | 0.0037 |
| 200 | 8,000,000 | 20 | 0.0069 | 0.0135 | 0.0028 | 0.0304 | 0.0041 |

The cells are microseconds per site per step on the matched physics, for a fixed number of steps (`-f 0 -i STEPS` for open-Qmin and a zero cutoff for volterra FIRE). Euler cells time volterra's fused kernel `euler_step_fused_par` alone, without a residual evaluation. GPU cells include the upload and read-back. At N=100 volterra's GPU takes 0.0021 against open-Qmin's 0.0034 (ratio 1.62). Across sizes the GPU ratio ranges from 1.29 to 1.75 (N=20: 1.75, N=30: 1.64, N=50: 1.29, N=75: 1.42, N=100: 1.62, N=150: 1.55, N=200: 1.47). On the CPU, volterra's FIRE at its default of 32 threads takes 0.0095 against 0.0271 for one open-Qmin rank at N=100 (ratio 2.86). The CPU ratio varies with grid size (N=20: 0.49, N=30: 1.06, N=50: 2.26, N=75: 3.49, N=100: 2.86, N=150: 2.28, N=200: 2.24). open-Qmin's single rank is the faster code at N=20 and the two are level near N=30.

The library runner `run_dry_active_nematic_3d` takes 0.275 us/site/step at N=100. The runner takes 40 times the time of the fused kernel because it evaluates the mean order parameter (an eigenvalue solve per site) after every step. Euler figures in this document therefore use the fused kernel.

## GPU kernels and bandwidth

| Quantity | Mean | Samples |
| :--- | ---: | ---: |
| Achieved copy bandwidth (GB/s) | 324.2 | 4 |
| Kernel launch overhead (us) | 1.50 | 4 |
| Host-to-device upload, N=100 field, 40 MB (ms) | 3.12 | 4 |
| Bandwidth floor per iteration, no reset (ms) | 3.109 | 4 |
| Split force pair, trq2 and force (ms per launch) | 1.415 | 1 |
| Fused AoS force kernel (ms per launch) | 0.763 | 1 |
| Fused SoA force kernel (ms per launch) | 0.782 | 1 |

Copy bandwidth reaches 324 GB/s. The floor row divides 1008n bytes per iteration (the split-bookkeeping traffic taken from the kernel sources) by that bandwidth. A fused volterra iteration falls a little below the floor at 3.03 ms, including upload and read-back, because the stencil reads are partly served from L2 and fused bookkeeping moves fewer bytes. Against the split pair, the fused force kernel takes 46.1 per cent less time. The structure-of-arrays variant is 2.6 per cent slower than the array-of-structures kernel in `fire_minimize`. Uploading the 40 MB field takes 3.12 ms (6.4 per cent of the tuned run).

## CPU thread scaling

| Threads | Euler (us/site/step) | Euler speedup | FIRE to 1e-3 (s) | FIRE speedup | FIRE steps |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0281 | 1.0x | 0.4811 | 1.0x | 16 |
| 2 | 0.0158 | 1.8x | 0.2710 | 1.8x | 16 |
| 4 | 0.0099 | 2.8x | 0.2025 | 2.4x | 16 |
| 8 | 0.0072 | 3.9x | 0.1890 | 2.5x | 16 |
| 16 | 0.0069 | 4.1x | 0.1913 | 2.5x | 16 |
| 32 | 0.0069 | 4.1x | 0.2074 | 2.3x | 16 |

Euler cells time the fused kernel for 50 steps on 100^3. FIRE cells time the matched run to the `1e-3` target with `matched_tuned`. Euler gains a factor of 4.1 at 16 threads and nothing from the second hardware thread of each core. FIRE gains at most a factor of 2.5 at 8 threads (0.189 s) and takes 0.191 s at 16 threads and 0.207 s at 32. Both kernels stream the field through memory and 16 cores share one memory system.

## Memory and process start-up

| Code | Configuration | Peak RSS (MB) | Relative to volterra CPU | Process wall-clock (s) |
| :--- | :--- | ---: | ---: | ---: |
| volterra | CPU FIRE | 154 | 1.0x | 0.49 |
| volterra | GPU FIRE (host RSS) | 289 | 1.9x | 0.49 |
| open-Qmin | CPU, 1 rank | 448 | 2.9x | 2.41 |
| open-Qmin | GPU (host RSS) | 618 | 4.0x | 2.30 |
| Ludwig | CPU, 32 threads, lattice Boltzmann | 1095 | 7.1x | 5.38 |

| Code | Quantity | Mean (s) | Min (s) | Max (s) |
| :--- | :--- | ---: | ---: | ---: |
| volterra GPU | CUDA context and module load | 0.15 | 0.13 | 0.21 |
| open-Qmin GPU | process wall-clock minus reported time | 2.23 | 2.21 | 2.28 |
| open-Qmin CPU | process wall-clock minus reported time | 1.92 | 1.91 | 1.92 |

The memory table gives peak resident set size at N=100. volterra's CPU run needs 154 MB. open-Qmin on one CPU rank needs 448 MB (2.9x) and Ludwig 1095 MB (7.1x). The GPU rows show host memory only. volterra's process wall-clock includes initial-field generation, one warm-up and one timed run. open-Qmin spends 2.2 s on the GPU and 1.9 s on the CPU between process start and the timed region (MPI initialisation, context creation and field setup). volterra's CUDA context and module load takes 0.15 s (range 0.13 to 0.21). These start-up times lie outside the timed regions of every table above.

## Convergence at N=50

| Target | Code | Configuration | Steps | Mean (s) | Repeats |
| :--- | :--- | :--- | ---: | ---: | ---: |
| 1e-3 | open-Qmin | CPU, 1 rank | 59 | 0.133 | 3 |
| 1e-3 | open-Qmin | GPU | 57 | 0.020 | 6 |
| 1e-3 | volterra | CPU FIRE, open-Qmin constants | 58 | 0.060 | 3 |
| 1e-3 | volterra | CPU FIRE, `matched_tuned` | 22 | 0.024 | 3 |
| 1e-4 | open-Qmin | CPU, 1 rank | 1076 | 2.169 | 3 |
| 1e-4 | open-Qmin | GPU | 358 | 0.103 | 6 |
| 1e-4 | volterra | CPU FIRE, open-Qmin constants | 69 | 0.072 | 3 |
| 1e-4 | volterra | CPU FIRE, `matched_tuned` | 39 | 0.039 | 3 |
| 1e-3 | volterra | CPU Euler, `dt=0.0005` | 297 | 0.432 | 1 |

The rows compare open-Qmin's FIRE with its own constants against volterra's FIRE with open-Qmin's constants and with `matched_tuned`, on the matched physics at N=50, to two targets. One Euler run to `1e-3` is included. open-Qmin's CPU build takes 59 steps to `1e-3` and 1076 to `1e-4`. Its GPU build takes 57 and 358 from its own random field. volterra with its tuned constants takes 22 steps to `1e-3`, against 58 with open-Qmin's constants. Euler at `dt=0.0005` reaches `1e-3` in 297 steps and 0.432 s. The Euler time is 17.9 times the tuned FIRE time. Euler ran once.

## Braid analysis throughput

| Path | Golden (ns/site) | Silver (ns/site) | Speed-up against Python |
| :--- | ---: | ---: | ---: |
| volterra, native Rust | 2.9 | 2.9 | 212x |
| volterra through PyO3 | 45.5 | 45.6 | 13x |
| Python reference (`braid_tracker_v2.py`) | 612.1 | 611.2 | 1x |

| Path | Golden detection (ms) | Golden track and word (ms) | Silver detection (ms) | Silver track and word (ms) |
| :--- | ---: | ---: | ---: | ---: |
| volterra, native Rust | 3.46 | 0.009 | 3.49 | 0.012 |
| volterra through PyO3 | 54.64 | 0.040 | 54.76 | 0.047 |
| Python reference (`braid_tracker_v2.py`) | 734.51 | 0.320 | 733.41 | 0.403 |

The input is 120 frames of 100x100 grids of the golden (3-defect) and silver (4-defect) orbits, run single-threaded, identical for all three paths. The reference is `volterra-braid/oracle/braid_tracker_v2.py`, a transcription of the published `braid_tracker.py` scheme (per-cell Jacobian, flood-fill clustering, greedy tracking) with plotting and I/O removed. Each row is the mean of three runs. Native Rust detects defects at 2.9 ns/site, 212 times faster than the Python reference. Through PyO3 the speed-up is 13 times, because each 10,000-element grid is copied to a Python list per call. Braid words from the PyO3 path and the Python reference match for both configurations. Tracking and word extraction take under a millisecond in every path.

## Ludwig

| Code | Configuration | us/site/step | Peak RSS (MB) |
| :--- | :--- | ---: | ---: |
| Ludwig (lattice Boltzmann, D3Q19) | CPU, 32 threads | 0.1520 | 1095 |
| Ludwig (lattice Boltzmann, D3Q19) | CPU, 1 thread | 1.3386 | 1098 |
| volterra (fused Euler) | CPU, all threads | 0.0069 | n/a |

The Ludwig source is release 0.24.0 (`78d83c51`). The existing `src/Ludwig.exe` is used as built (MPI and OpenMP, D3Q19, `-O3 -march=native`). `run_all.sh` does not rebuild it. `bench/ludwig.sh` writes its input: `lc_blue_phase` free energy on 100^3 with a random initial `Q`, hydrodynamics on, one MPI rank, 20 steps. The time is Ludwig's own `Time step loop` total. Ludwig advances a lattice Boltzmann fluid together with `Q` and volterra's dry Euler step has no flow. The table therefore compares time per step between codes with different physics. Ludwig takes 0.152 us/site/step on 32 threads and 1.339 on one. At N=100 Ludwig's step takes 22.2 times as long as volterra's fused Euler step and 16.0 times as long as its CPU FIRE step.

## History

The numbers below are superseded by this run. They live in the git history of this file before the commit that replaced it.

- First revision (August 2026). volterra had no minimiser and its Euler integrator never reached the target. The comparison was conceded.
- Second pass. FIRE was added on CPU and CUDA and the residual metric and initial condition were corrected. On non-matched physics volterra took 0.070 s against open-Qmin's 0.198 s to the literal target and 0.128 s at the scale-matched target (1.5 times).
- Third pass. volterra's FIRE constants were tuned and open-Qmin's left at its defaults. The margin was 2.96 times (0.067 s against 0.198 s) and 5.0 times to the literal target.
- Fourth pass. The cubic bulk term made the physics matched. With open-Qmin tuned and volterra's constants stale, open-Qmin led by 1.13 times (0.0641 s against 0.0725 s). With both retuned the two were level (0.0617 s against 0.0641 s) and open-Qmin's CPU led by 1.15 times.
- Fifth pass. FIRE bookkeeping was fused on GPU and CPU. The ratios were 1.35 times on the GPU (0.0471 s against 0.0638 s) and 2.48 times on the CPU (0.1911 s at 16 threads against 0.4748 s).
- Earlier sections now dropped. A per-step comparison of volterra's CPU Euler with an open-Qmin CUDA build for compute capability 8.9 (1.5 to 3.2 times). An Euler residual floor of 0.004 under a different metric. A large-N table of single-threaded open-Qmin timings.

Against the fifth pass this run reproduces the GPU ratio (1.34) and the CPU ratio (2.53). It differs in three places. volterra now leads with open-Qmin's own FIRE constants on both devices (1.54 on the GPU and 2.67 on the CPU). volterra's CPU FIRE is slower than one open-Qmin rank at N=20. The MPI rank sweep did not run.
