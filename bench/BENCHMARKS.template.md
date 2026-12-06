# Performance benchmarks

This document compares volterra's passive Landau–de Gennes relaxation on a 3D periodic grid with open-Qmin (CPU and CUDA) and Ludwig, and times volterra's braid analysis against its Python reference. Every number comes from one run of `bench/run_all.sh` on {{date}}. volterra is at `{{volterra_sha}}` (base `{{volterra_base}}`) and open-Qmin at `{{oqmin_sha}}` on the local branch `{{oqmin_branch}}`. Machine: {{machine_line}}. To reproduce, run `bench/run_all.sh`. The run took {{total_minutes}} minutes.

The desktop on this machine drives a 4K monitor at 240 Hz from the same GPU that runs the CUDA rows. This adds noise to every GPU timing. Before each GPU timing the script checks with `nvidia-smi --query-compute-apps` that no other compute process occupies the device. {{gpu_check_text}} The CPU rows waited for the one-minute load average to fall under 3.

## Method

- Physics. Landau–de Gennes free energy on a 100^3 periodic cubic grid (1,000,000 sites), one elastic constant, no activity, no flow. volterra's constants are open-Qmin's own defaults under the mapping `a_landau = 2a`, `b_landau = b`, `c_landau = 2c`, `k_r = L1`. They are `a_landau = -0.344`, `b_landau = -2.12`, `c_landau = 3.46` and `k_r = 4.64`. The timestep is `dt = 0.0005` and the uniaxial equilibrium is `S0 = 0.5866`.
- Initial condition. A fully random director field at magnitude `S0` on both sides. The two codes use different random number generators and start from different random fields.
- Target. Both codes stop when `sqrt(sum_i |f_i|^2) / N` reaches `1e-3`. The residual is open-Qmin's own quantity and volterra evaluates the same formula (`volterra_fd::fire::force_max_metric`).
- FIRE constants. "Defaults" are open-Qmin's own (`deltaTInc=1.1, alphaDec=0.9, nMin=4`) on both sides. "Tuned" are the constants that earlier sweeps found by one procedure on each side: `deltaTInc=2.0, alphaDec=0.99, nMin=0` for open-Qmin and `deltaTInc=2.5, alphaDec=0.7, nMin=0` for volterra (`FireParams::matched_tuned`). This run does not repeat the sweeps. open-Qmin takes the tuned constants through the flags `--fireDeltaTInc`, `--fireAlphaDec` and `--fireNMin` of a local, benchmark-only patch.
- What the time covers. open-Qmin reports its `minimization` profiler time. The timer starts at the first force evaluation. On the GPU that covers the host-to-device copy of the initial field. The timer excludes process start-up, MPI initialisation, CUDA context creation and initial-field generation. For volterra on the GPU the timer wraps `Device::fire_minimize`. That call performs the host-to-device upload, every iteration and the read-back of the field. The timer excludes `Device::new` (context and module load) and one untimed warm-up. For volterra on the CPU the timer wraps `fire_minimize_3d_par`. That call clones the initial field and evaluates the first force. The timer excludes initial-field generation and one untimed warm-up. Process start-up appears in the memory section.
- Repeats. Rows have six timed repeats on the GPU and three on the CPU. Tables report the mean and add minimum and maximum columns where listed.
- Correctness. Before timing, `volterra-cuda` compares the GPU minimiser with the CPU one (N=8 to full convergence, N=100 at the target, for every preset it times) and exits without timing if a check fails. All {{validation_checks}} comparisons in this run passed, the largest difference in `Q` being {{validation_max_diff}}.
- Builds. open-Qmin runs from `build-cuda` of its checkout (`-DCMAKE_CUDA_ARCHITECTURES=120a`, g++-15) on the GPU, and from a CPU-only build of the same checkout (`-DDISABLE_CUDA=ON`, Release) on the CPU. volterra's CPU code is the stable workspace in release mode. volterra's GPU code is `volterra-cuda`, built with cargo-oxide for the device's architecture.

## Matched-physics relaxation against open-Qmin

{{table:matched_tuned}}

With tuned constants on both sides, volterra's GPU minimiser reaches the target in {{v_gpu_t}} s against open-Qmin's {{oq_gpu_t}} s (ratio {{gpu_ratio}}). The step counts are {{oq_steps_t_gpu}} for open-Qmin and {{v_steps_t}} for volterra. On the CPU volterra takes {{v_cpu_best}} s at {{cpu_best_threads}} threads against {{oq_cpu_t}} s for one open-Qmin rank (ratio {{cpu_ratio}}). With one thread volterra takes {{v_cpu_1t}} s (ratio {{cpu_ratio_1t}}). Sixteen threads take {{v_cpu_16}} s and thirty-two {{v_cpu_32}} s. A 32-thread pool works as a 16-thread one because the CPU sweeps run at most one worker per physical core. The split-bookkeeping row is the same minimiser with five bookkeeping kernels where the fused path has two. Fusing them cuts the GPU time by {{fused_vs_split}} per cent. Both paths take the same steps and their converged fields differ by {{fused_split_diff}}.

{{table:matched_defaults}}

With open-Qmin's own FIRE constants on both sides the ratios are {{gpu_ratio_defaults}} on the GPU ({{v_gpu_d}} s against {{oq_gpu_d}} s) and {{cpu_ratio_d}} on the CPU at 16 threads ({{v_cpu_d16}} s against {{oq_cpu_d}} s). The one-thread ratio is {{cpu_ratio_d_1t}} ({{v_cpu_d1}} s). Step counts are {{oq_steps_d_gpu}} and {{v_steps_d}} on the GPU, and {{oq_steps_d_cpu}} and {{v_steps_d_cpu}} on the CPU. Tuning shortens each of the four runs by a factor of {{tuning_gain_range}}.

{{table:mpi}}

{{mpi_text}}

## Per-step throughput by grid size

{{table:throughput}}

The cells are microseconds per site per step on the matched physics, for a fixed number of steps (`-f 0 -i STEPS` for open-Qmin and a zero cutoff for volterra FIRE). Euler cells time volterra's fused kernel `euler_step_fused_par` alone, without a residual evaluation. GPU cells include the upload and read-back. At N=100 volterra's GPU takes {{thr100_vgpu}} against open-Qmin's {{thr100_og}} (ratio {{thr100_gpu_ratio}}). Across sizes the GPU ratio ranges from {{thr_gpu_ratio_range}} ({{thr_gpu_ratio_by_n}}). On the CPU, volterra's FIRE at its default of {{threads}} threads takes {{thr100_fire}} against {{thr100_oc}} for one open-Qmin rank at N=100 (ratio {{thr100_cpu_ratio}}). The CPU ratio varies with grid size ({{thr_cpu_ratio_by_n}}). volterra's CPU FIRE leads one open-Qmin rank at every size, N=20 included.

The library runner `run_dry_active_nematic_3d` takes {{runner_us}} us/site/step at N=100. The runner takes {{runner_ratio}} times the time of the fused kernel because it evaluates the mean order parameter (an eigenvalue solve per site) after every step. Euler figures in this document therefore use the fused kernel.

## GPU kernels and bandwidth

{{table:kernels}}

Copy bandwidth reaches {{bw}} GB/s. The floor row divides 1008n bytes per iteration (the split-bookkeeping traffic taken from the kernel sources) by that bandwidth. A fused volterra iteration falls a little below the floor at {{gpu_ms_per_step}} ms, including upload and read-back, because the stencil reads are partly served from L2 and fused bookkeeping moves fewer bytes. Against the split pair, the fused force kernel takes {{fused_kernel_gain}} per cent less time. The structure-of-arrays variant is {{soa_vs_aos}} per cent slower than the array-of-structures kernel in `fire_minimize`. Uploading the 40 MB field takes {{h2d_ms}} ms ({{h2d_pct}} per cent of the tuned run).

## CPU thread scaling

{{table:scaling}}

Euler cells time the fused kernel for 50 steps on 100^3. FIRE cells time the matched run to the `1e-3` target with `matched_tuned`. Euler gains a factor of {{scaling_best_euler_speedup}} at {{scaling_best_euler_threads}} threads and nothing from the second hardware thread of each core. FIRE gains at most a factor of {{scaling_best_fire_speedup}} at {{scaling_best_threads}} threads. It takes {{fire8}} s at 8 threads, {{fire16}} s at 16 and {{fire32}} s at 32. Both kernels stream the field through memory and 16 cores share one memory system. Per step the FIRE sweep reads and writes three fields (`Q`, the velocity and the force) where the Euler sweep reads and writes `Q` alone.

## Memory and process start-up

{{table:memory}}

{{table:startup}}

The memory table gives peak resident set size at N=100. volterra's CPU run needs {{rss_v}} MB. open-Qmin on one CPU rank needs {{rss_oc}} MB ({{rss_oc_ratio}}) and Ludwig {{rss_l}} MB ({{rss_l_ratio}}). The GPU rows show host memory only. volterra's process wall-clock includes initial-field generation, one warm-up and one timed run. open-Qmin spends {{oq_gpu_startup}} s on the GPU and {{oq_cpu_startup}} s on the CPU between process start and the timed region (MPI initialisation, context creation and field setup). volterra's CUDA context and module load takes {{ctx_mean}} s (range {{ctx_min}} to {{ctx_max}}). These start-up times lie outside the timed regions of every table above.

## Convergence at N=50

{{table:convergence}}

The rows compare open-Qmin's FIRE with its own constants against volterra's FIRE with open-Qmin's constants and with `matched_tuned`, on the matched physics at N=50, to two targets. One Euler run to `1e-3` is included. open-Qmin's CPU build takes {{oq50_steps_3}} steps to `1e-3` and {{oq50_steps_4}} to `1e-4`. Its GPU build takes {{oq50g_steps_3}} and {{oq50g_steps_4}} from its own random field. volterra with its tuned constants takes {{conv_tuned_steps}} steps to `1e-3`, against {{conv_def_steps}} with open-Qmin's constants. Euler at `dt=0.0005` reaches `1e-3` in {{euler_steps}} steps and {{euler_time}} s. The Euler time is {{euler_vs_fire}} times the tuned FIRE time. Euler ran once.

## Braid analysis throughput

{{table:braid_detect}}

{{table:braid_full}}

The input is 120 frames of 100x100 grids of the golden (3-defect) and silver (4-defect) orbits, run single-threaded, identical for all three paths. The reference is `volterra-braid/oracle/braid_tracker_v2.py`, a transcription of the published `braid_tracker.py` scheme (per-cell Jacobian, flood-fill clustering, greedy tracking) with plotting and I/O removed. Each row is the mean of three runs. Native Rust detects defects at {{braid_native_ns}} ns/site, {{braid_native_x}} times faster than the Python reference. Through PyO3 the speed-up is {{braid_pyo3_x}} times, because each 10,000-element grid is copied to a Python list per call. {{braid_words_text}} Tracking and word extraction take under a millisecond in every path.

## Ludwig

{{table:ludwig}}

The Ludwig source is release 0.24.0 (`{{ludwig_sha}}`). The existing `src/Ludwig.exe` is used as built (MPI and OpenMP, D3Q19, `-O3 -march=native`). `run_all.sh` does not rebuild it. `bench/ludwig.sh` writes its input: `lc_blue_phase` free energy on 100^3 with a random initial `Q`, hydrodynamics on, one MPI rank, 20 steps. The time is Ludwig's own `Time step loop` total. Ludwig advances a lattice Boltzmann fluid together with `Q` and volterra's dry Euler step has no flow. The table therefore compares time per step between codes with different physics. Ludwig takes {{ludwig_us32}} us/site/step on 32 threads and {{ludwig_us1}} on one. At N=100 Ludwig's step takes {{ludwig_ratio_euler}} times as long as volterra's fused Euler step and {{ludwig_ratio_fire}} times as long as its CPU FIRE step.

## Active nematics against Ludwig and Dedalus

This section compares volterra's 3D active nematic runners with Ludwig 0.24.0 and Dedalus 3.0.4. The runners are `run_wet_active_nematic_3d` (Beris–Edwards with a Stokes flow) and `run_dry_active_nematic_3d` in `volterra-fd/src/runner_3d.rs`. `bench/active/run_active.py` drives all three codes from the same initial field and `bench/run_all.sh --section active` reproduces every number here. The section ran on its own and took {{active_minutes}} minutes. Its raw log is `bench/results/raw/active.log` and its tables come from `bench/results/csv/active_*.csv`.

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

{{table:active_dispersion_summary}}

The initial field is a uniform director along `x` plus sixteen cosines of amplitude `1e-6` in `Q_xy` along `x`. The box is 256x4x4 and the wavenumbers are `k = 2 pi m/256` for `m = 1..16`. Each code runs 4000 time units. A least-squares fit of `ln |Q_xy(k)|` over `1500 <= t <= 4000` gives the growth rate of each mode. volterra and Ludwig take `dt = 1` and Dedalus `dt = 4`. Each theory value is the largest eigenvalue of the linearised equations that has the mode in it. volterra's model enters twice: in the continuum, and with volterra's central-difference symbols and Euler step (its discrete theory). Beris–Edwards enters with and without fluid inertia. The medians leave out modes whose rate lies within `2e-5` of zero, where a relative error means little. The full table below gives rates in units of `1e-4` per time unit.

volterra's measured rates match its discrete linear theory to the six digits the CSV records (median relative difference {{disp_active_xi07_vd_med}} at `xi = 0.7` and {{disp_active_xi0_vd_med}} at `xi = 0`). Its Stokes solve, corotation and Euler step do what its stated equations say. Against the continuum theory of the same model its median error is {{disp_active_xi07_v_med}}. The worst case is {{disp_active_xi07_v_worst}} at the largest wavenumber, from second-order truncation at `k dx` up to 0.39. Dedalus matches the continuum theory to {{disp_active_xi07_dedalus_med}}. Ludwig follows Beris–Edwards with inertia to a median {{disp_active_xi07_l_med}} at `xi = 0.7` and {{disp_active_xi0_l_med}} at `xi = 0`. Its largest departures sit at the longest mode, still settling from a fluid started at rest, and next to the neutral wavenumber.

The gap between volterra and Ludwig in this test comes from the models. With `xi = 0.7` volterra's longest bend mode grows at 0.57 in units of `1e-3`. Beris–Edwards in the Stokes limit gives 1.0 for the same mode because volterra has no `(2 xi/3) D` corotation term. Without backflow volterra also damps short modes more weakly. Its neutral wavenumber at `xi = 0.7` is 0.21 against Ludwig's 0.18. The median gap between the two models' theories is {{disp_active_xi07_model_gap}} at `xi = 0.7` and {{disp_active_xi0_model_gap}} at `xi = 0`. In the passive set (`zeta = 0`) volterra's wet runner has no flow at all. Its director decays at `Gamma kappa k^2`. Beris–Edwards adds `kappa k^2 q^2/(2 eta)` through the backflow, and volterra's rate is {{disp_passive_model_gap}} below it.

{{table:active_dispersion}}

### Field agreement from a smooth initial field

{{table:active_fields}}

The initial field is a smooth director field without defects on a 16^3 box (`ic_smooth` in `bench/active/active_lib.py`). Every resolution samples the same continuum field. Each code runs to `T = 200` with `xi = 0.7` in two sets: active (`zeta = 0.01`) and passive (`zeta = 0`). volterra takes `dt = 0.1` and its time error stays far below its space error. The error is the relative L2 norm of the difference in the change `Q(T) - Q(0)` and in `u(T)`. Both fields are resampled spectrally onto the coarser of the two grids. volterra is measured against Dedalus solving volterra's equations and Ludwig against Dedalus solving Beris–Edwards. Each code thus meets the model it solves. The Dedalus rows give the reference's own resolution error. "Order" is the observed order between a grid and the one at half its spacing.

volterra's active error falls from {{fld_active_volterra_16_dq}} at `dx = 1` to {{fld_active_volterra_32_dq}} at `dx = 0.5` and {{fld_active_volterra_64_dq}} at `dx = 0.25`. The observed orders are {{fld_active_volterra_32_order}} and {{fld_active_volterra_64_order}}. Its velocity error falls from {{fld_active_volterra_16_u}} to {{fld_active_volterra_64_u}}. Both are second order like its stencils. The passive set shows the same orders. In the passive set the wet and dry runners agree to 1e-14 (the log line `volterra wet against dry`) and the wet runner's flow is exactly zero. volterra's dry runner is its wet runner without a flow. Both solve the Dedalus reference's equations at `zeta = 0`.

Ludwig at its native `dx = 1` has an error of {{fld_active_ludwig_16_dq}} in `Q`, near volterra's {{fld_active_volterra_16_dq}} at the same spacing. Its velocity differs from Beris–Edwards in the Stokes limit by {{fld_active_ludwig_16_u}}. In the passive set the difference is {{fld_passive_ludwig_16_u}} at `dx = 1` and {{fld_passive_ludwig_32_u}} at `dx = 0.5`. It does not fall with the grid spacing and less than one per cent of it is compressible. This comparison could not trace it further than a difference between Ludwig's discrete stress and the continuum one. The passive `Q` error falls from {{fld_passive_ludwig_16_dq}} to {{fld_passive_ludwig_32_dq}}.

Refining Ludwig further failed. In the active set at `dx = 0.5` (lattice `kappa' = 0.16`) Ludwig grows a flow of its own after about 100 time units. By `T = 200` it reaches 15 times the physical speed and the `Q` error is {{fld_active_ludwig_32_dq}}. Side runs at the same spacing with `xi = 0` or `zeta = 0` stay bounded. At `dx = 0.25` the explicit `Q` update needs `s <= 0.58`. Both sets diverged to non-finite values with `s = 0.5`.

### Active turbulence

{{table:active_turbulence}}

These runs start from smoothed random director fields with a different seed for each run, at `zeta = 0.01`, `xi = 0`, `A0 = 0.1` and `kappa = 0.02`. At `xi = 0` the two corotation forms coincide and Ludwig's passive stress is the remaining model difference. Each code ran two independent starts on 32^3 for 24000 time units. One start per code on 48^3 for 16000 time units checks the box size. Statistics are sampled every 400 time units after a burn-in of 4000. Each error bar is the larger of the spread between seeds and the block-average error over five time windows. Line length per volume counts the plaquettes around which the director reverses on transport. It multiplies that count by the spacing and divides by 1.5, the mean number of plaquettes a randomly oriented line crosses per unit length. Correlation lengths are where the radially averaged correlation of `Q - <Q>` and of `u` falls to `1/e`. The spectral centroid is that of the shell-summed kinetic energy spectrum `E(k)`. `bench/results/csv/active_spectra.csv` lists the normalised spectra.

On 32^3 volterra's line length per volume differs from Ludwig's by {{turb_line_density_diff_32}} per cent, its `Q` correlation length by {{turb_ell_q_diff_32}} per cent and its rms speed by {{turb_u_rms_diff_32}} per cent. On 48^3 the line density gap is {{turb_line_density_diff_48}} per cent and the `Q` correlation length gap {{turb_ell_q_diff_48}} per cent. The 48^3 rows come from one start per code and their error bars from time windows alone. They understate the spread between starts that the 32^3 rows show. Both gaps point the way the linear theory does: without backflow volterra damps short wavelengths more weakly, keeps more line and orders over shorter distances. The rms speed, velocity correlation length, spectral centroid and mean order parameter agree within the error bars on both grids.

In both codes 81 to 94 per cent of the kinetic energy sits in the lowest shell. The velocity statistics therefore measure the box as much as the flow. volterra's velocity spectrum is two to three times Ludwig's in the shells next to the grid's Nyquist wavenumber, at an energy fraction near `1e-7`. The cause is the divisor `eta sin^2(k dx)/dx^2` in its Stokes solve. That divisor tends to zero at the Nyquist wavenumber, and grid-scale forcing then drives a grid-scale flow as strongly as the longest mode does.

### Wall time per simulated time unit

{{table:active_cost}}

Each time is the code's own measure per simulated time unit. For volterra it is the wall time inside the runner (`WALL_S` from `volterra-fd/examples/active_compare.rs`, snapshot writes included). For Ludwig it is the `Time step loop` total and for Dedalus the time-stepping loop. volterra's wet runner is serial. Its Stokes FFT, advection, corotation and molecular field run on one thread whatever `RAYON_NUM_THREADS` says. After every step it also computes the mean order parameter by an eigenvalue solve at each site. Ludwig ran on 8 OpenMP threads. On 32^3 turbulence volterra takes {{cost_turbulence_volterra_32}} ms per time unit at `dt = 1` against Ludwig's {{cost_turbulence_ludwig_32}} ms. On 48^3 the ratio is {{cost_turbulence_volterra_48}} ms against {{cost_turbulence_ludwig_48}} ms. Ludwig is about twice as fast per time unit on both grids at equal `dt`. volterra's explicit diffusion bound `2 dx^2/(12 Gamma kappa)` is 25 at the turbulence constants and Ludwig's lattice fixes `dt = 1`. This comparison did not measure volterra's accuracy at larger steps. In the field test volterra at `dx = 0.5` reaches a `Q` error of {{fld_active_volterra_32_dq}} against its model and Ludwig at `dx = 1` an error of {{fld_active_ludwig_16_dq}} against its own. volterra spends {{cost_fields_active_volterra_32}} ms per time unit there and Ludwig {{cost_fields_active_ludwig_16}} ms. volterra's step of `dt = 0.1` in that test keeps its time error negligible and is ten times smaller than Ludwig's.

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

Against the sixth pass this run reproduces the GPU ratio ({{gpu_ratio}}). Between the two runs the CPU kernels changed. The tuned CPU ratio moves from 2.53 to {{cpu_ratio}} and the ratio with open-Qmin's own constants from 2.67 to {{cpu_ratio_d}}. Neither run swept MPI ranks.
