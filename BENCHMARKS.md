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
