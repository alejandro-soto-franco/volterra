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
