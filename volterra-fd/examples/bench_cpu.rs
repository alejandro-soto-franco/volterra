//! CPU benchmark driver for `bench/run_all.sh`: matched-physics FIRE and Euler
//! on a 3D periodic grid, scored by open-Qmin's residual quantity.
//!
//! The physics is the matched set of `BENCHMARKS.md`: volterra's
//! `(a_landau, b_landau, c_landau, k_r)` are open-Qmin's own defaults
//! `(a, b, c, L1) = (-0.172, -2.12, 1.73, 4.64)` under the mapping
//! `a_landau = 2a`, `b_landau = b`, `c_landau = 2c`, `k_r = L1`, with
//! `dt = 0.0005` and a fully random director field at the bulk magnitude
//! (`QField3D::random_director_field`, seed 42).
//!
//! Every line starts with a tag the report generator parses. Only the
//! minimisation call is timed: the initial field and the parameters are built
//! beforehand. The call includes cloning the initial field and the first force
//! evaluation, as open-Qmin's timed region includes its first `computeForces`.
//!
//! Usage (thread count from `RAYON_NUM_THREADS`):
//!
//! ```text
//! bench_cpu fire-target  N PRESET REPS [TARGET]   FIRE to the target (default 1e-3)
//! bench_cpu euler-target N MAX_STEPS REPS  Euler to the 1e-3 target, no warm-up
//! bench_cpu fire-steps   N STEPS PRESET REPS   fixed number of FIRE steps
//! bench_cpu euler-steps  N STEPS REPS      fixed number of fused Euler steps
//! bench_cpu runner-steps N STEPS REPS      the same through run_dry_active_nematic_3d
//! ```
//!
//! `PRESET` is `defaults` (open-Qmin's own FIRE constants) or `tuned`
//! (`FireParams::matched_tuned`). Each mode runs one untimed warm-up and then
//! `REPS` timed repetitions.

use std::time::Instant;

use volterra_core::{ActiveNematicParams3D, QField3D};
use volterra_fd::{
    FireParams, beris_edwards_rhs_3d_par_dry, euler_step_fused_par, euler_step_par,
    fire_minimize_3d_par, force_max_metric, run_dry_active_nematic_3d,
};

const TARGET: f64 = 1e-3;
const SEED: u64 = 42;

fn matched(n: usize) -> ActiveNematicParams3D {
    let mut p = ActiveNematicParams3D::default_test();
    p.nx = n;
    p.ny = n;
    p.nz = n;
    p.zeta_eff = 0.0;
    p.noise_amp = 0.0;
    p.dt = 0.0005;
    p.a_landau = 2.0 * -0.172;
    p.b_landau = -2.12;
    p.c_landau = 2.0 * 1.73;
    p.k_r = 4.64;
    p
}

fn s0(p: &ActiveNematicParams3D) -> f64 {
    let a = p.a_eff();
    let disc = 9.0 * p.b_landau * p.b_landau - 48.0 * a * p.c_landau;
    (-3.0 * p.b_landau + disc.sqrt()) / (8.0 * p.c_landau)
}

fn fire_params(preset: &str, dt: f64, cutoff: f64, max_it: usize) -> FireParams {
    match preset {
        "defaults" => FireParams::open_qmin_defaults(dt, cutoff, max_it),
        "tuned" => FireParams::matched_tuned(dt, cutoff, max_it),
        other => panic!("unknown preset {other}; expected defaults|tuned"),
    }
}

fn arg<T: std::str::FromStr>(args: &[String], i: usize, what: &str) -> T {
    args.get(i)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("missing or invalid argument {i} ({what})"))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("");
    let n: usize = arg(&args, 2, "N");
    let p = matched(n);
    let q0 = QField3D::random_director_field(n, n, n, p.dx, s0(&p), SEED);
    let sites = (n * n * n) as f64;
    let threads = rayon::current_num_threads();

    match mode {
        "fire-target" => {
            let preset = args[3].clone();
            let reps: usize = arg(&args, 4, "REPS");
            let target: f64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(TARGET);
            let params = fire_params(&preset, p.dt, target, 20_000);
            let _ = fire_minimize_3d_par(&q0, &p, &params, 0.0);
            for rep in 0..reps {
                let t0 = Instant::now();
                let r = fire_minimize_3d_par(&q0, &p, &params, 0.0);
                let wall = t0.elapsed().as_secs_f64();
                println!(
                    "BENCH fire-target preset={preset} target={target:e} n={n} threads={threads} rep={rep} steps={} force_max={:.6e} converged={} wall={wall:.6}",
                    r.iterations, r.force_max, r.converged
                );
            }
        }
        "euler-target" => {
            let max_steps: usize = arg(&args, 3, "MAX_STEPS");
            let reps: usize = arg(&args, 4, "REPS");
            // No warm-up: the run is long enough that first-touch cost is noise.
            for rep in 0..reps {
                let mut q = q0.clone();
                let t0 = Instant::now();
                let mut force_max = f64::INFINITY;
                let mut step = 0usize;
                while step < max_steps {
                    let rhs = beris_edwards_rhs_3d_par_dry(&q, &p, 0.0);
                    force_max = force_max_metric(&rhs);
                    if force_max <= TARGET {
                        break;
                    }
                    q = euler_step_par(&q, p.dt, &rhs);
                    step += 1;
                }
                let wall = t0.elapsed().as_secs_f64();
                println!(
                    "BENCH euler-target n={n} threads={threads} rep={rep} steps={step} force_max={force_max:.6e} converged={} wall={wall:.6}",
                    force_max <= TARGET
                );
            }
        }
        "fire-steps" => {
            let steps: usize = arg(&args, 3, "STEPS");
            let preset = args[4].clone();
            let reps: usize = arg(&args, 5, "REPS");
            // A zero cutoff is never met, so exactly `steps` iterations run.
            let params = fire_params(&preset, p.dt, 0.0, steps);
            let _ = fire_minimize_3d_par(&q0, &p, &params, 0.0);
            for rep in 0..reps {
                let t0 = Instant::now();
                let r = fire_minimize_3d_par(&q0, &p, &params, 0.0);
                let wall = t0.elapsed().as_secs_f64();
                println!(
                    "BENCH fire-steps preset={preset} n={n} threads={threads} rep={rep} steps={} wall={wall:.6} us_site_step={:.6}",
                    r.iterations,
                    wall * 1e6 / (sites * r.iterations as f64)
                );
            }
        }
        "euler-steps" => {
            // The fused Euler kernel alone: one pass per vertex, no per-step
            // statistics.
            let steps: usize = arg(&args, 3, "STEPS");
            let reps: usize = arg(&args, 4, "REPS");
            for rep in 0..=reps {
                let mut q = q0.clone();
                let t0 = Instant::now();
                for step in 0..steps {
                    euler_step_fused_par(&mut q, &p, step as f64 * p.dt);
                }
                let wall = t0.elapsed().as_secs_f64();
                if rep == 0 {
                    continue; // untimed warm-up
                }
                println!(
                    "BENCH euler-steps n={n} threads={threads} rep={} steps={steps} wall={wall:.6} us_site_step={:.6}",
                    rep - 1,
                    wall * 1e6 / (sites * steps as f64)
                );
            }
        }
        "runner-steps" => {
            // `run_dry_active_nematic_3d`, which also computes the mean order
            // parameter after every step.
            let steps: usize = arg(&args, 3, "STEPS");
            let reps: usize = arg(&args, 4, "REPS");
            let out = std::env::temp_dir().join("volterra_bench_cpu");
            std::fs::create_dir_all(&out).ok();
            for rep in 0..=reps {
                let t0 = Instant::now();
                let _ = run_dry_active_nematic_3d(&q0, &p, steps, steps + 1, &out, false);
                let wall = t0.elapsed().as_secs_f64();
                if rep == 0 {
                    continue; // untimed warm-up
                }
                println!(
                    "BENCH runner-steps n={n} threads={threads} rep={} steps={steps} wall={wall:.6} us_site_step={:.6}",
                    rep - 1,
                    wall * 1e6 / (sites * steps as f64)
                );
            }
        }
        other => panic!(
            "unknown mode '{other}'; expected fire-target|euler-target|fire-steps|euler-steps|runner-steps"
        ),
    }
}
