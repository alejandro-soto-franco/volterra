//! FIRE (Fast Inertial Relaxation Engine) minimiser for the 3D passive
//! Landau–de Gennes free energy, against the same molecular field the
//! Euler time stepper already computes (`beris_edwards_rhs_3d_par_dry`).
//!
//! Ported step for step from open-Qmin's reference implementation
//! (`src/updaters/energyMinimizerFIRE.{h,cpp}`, `velocityVerlet.cpp`). The
//! two codes are measured against the same stopping quantity. In particular
//! `force_max` keeps the name inherited from open-Qmin's `getMaxForce()` but
//! is `sqrt(sum_i |f_i|^2) / N`, the root-sum-square of the per-site force
//! vector divided by the site count. Using this norm exactly keeps
//! the "time to reach 1e-3" comparison in `BENCHMARKS.md` like for like.
//!
//! ## Algorithm
//!
//! Each FIRE iteration is one velocity-Verlet step against the force field
//! `f = beris_edwards_rhs_3d_par_dry(q, p, t)` (mass = 1, matching
//! open-Qmin's `velocityVerlet::integrateEOMCPU`):
//!
//! ```text
//! d  = deltaT * v + 0.5 * deltaT^2 * f_old
//! v += 0.5 * deltaT * f_old
//! q += d
//! f_new = force(q)
//! v += 0.5 * deltaT * f_new
//! ```
//!
//! followed by the FIRE velocity mixing and adaptive-timestep rule
//! (`energyMinimizerFIRE::fireStepCPU`):
//!
//! ```text
//! forceNorm    = sum_i |f_i|^2
//! velocityNorm = sum_i |v_i|^2
//! Power        = sum_i f_i . v_i
//! forceMax     = sqrt(forceNorm) / N
//! scaling      = sqrt(velocityNorm / forceNorm)   (0 if forceNorm == 0)
//! v            = (1 - alpha) * v + alpha * scaling * f
//! ```
//!
//! and, on a Power sign check performed every step except every 500th
//! iteration (open-Qmin's own quirk, kept for parity): either accelerate
//! (grow deltaT, shrink alpha) after `n_min` consecutive steps of positive
//! power, or reset (shrink deltaT, restore alpha, zero the velocity).

use rayon::prelude::*;
use volterra_core::ActiveNematicParams3D;
use volterra_core::QField3D;

use crate::beris_3d::beris_edwards_rhs_3d_par_dry;
use crate::mol_field_3d::{
    FieldCoeffs, SharedPtr, block_rows, chunk_range, for_each_chunk, for_each_row_site,
    max_slab_chunks, slab_chunks, y_blocks,
};

/// FIRE tuning parameters, matching open-Qmin's own defaults
/// (`openQmin.cpp`'s `energyMinimizerFIRE` construction) unless overridden.
#[derive(Debug, Clone, Copy)]
pub struct FireParams {
    /// Initial (and per-reset floor-relative) MD timestep.
    pub delta_t: f64,
    /// Minimum timestep: fixed at `0.01 * delta_t` at construction, exactly
    /// as open-Qmin's `setDeltaT` does.
    pub delta_t_min: f64,
    /// Maximum timestep the adaptive rule may grow to.
    pub delta_t_max: f64,
    /// Growth factor applied to `deltaT` on sustained positive power.
    pub delta_t_inc: f64,
    /// Shrink factor applied to `deltaT` on a reset.
    pub delta_t_dec: f64,
    /// Starting value of the velocity-mixing parameter `alpha`, restored on
    /// every reset.
    pub alpha_start: f64,
    /// Shrink factor applied to `alpha` on sustained positive power.
    pub alpha_dec: f64,
    /// Floor `alpha` may not decay below.
    pub alpha_min: f64,
    /// Consecutive positive-power steps required before `deltaT`/`alpha`
    /// start adapting.
    pub n_min: i32,
    /// Stop when `force_max <= force_cutoff`.
    pub force_cutoff: f64,
    /// Hard iteration ceiling.
    pub max_iterations: usize,
}

impl FireParams {
    /// open-Qmin's own default FIRE parameters (`openQmin.cpp`), parameterised
    /// by the initial timestep and the target residual.
    pub fn open_qmin_defaults(delta_t: f64, force_cutoff: f64, max_iterations: usize) -> Self {
        Self {
            delta_t,
            delta_t_min: delta_t * 0.01,
            delta_t_max: 100.0 * delta_t,
            delta_t_inc: 1.1,
            delta_t_dec: 0.95,
            alpha_start: 0.99,
            alpha_dec: 0.9,
            alpha_min: 0.0,
            n_min: 4,
            force_cutoff,
            max_iterations,
        }
    }

    /// Retuned for volterra's own bulk/elastic constants, which differ from
    /// open-Qmin's (see `BENCHMARKS.md`'s "Scale mismatch" caveat): open-Qmin
    /// tuned `delta_t_inc`, `alpha_dec` and `n_min` for its own energy
    /// landscape, and those values need not be optimal for a
    /// different one. A sweep over these three constants
    /// (`volterra-solver/examples/sweep_fire_params.rs`) at fixed
    /// initial condition and every other parameter cuts the
    /// scale-matched-target step count at N=100 from 43 to 19 (56%),
    /// consistently across four random seeds. Grows
    /// the adaptive timestep faster (`delta_t_inc`), decays `alpha` faster on
    /// a good run (`alpha_dec`), and drops the run-up delay before adapting
    /// at all (`n_min = 0`).
    pub fn volterra_tuned(delta_t: f64, force_cutoff: f64, max_iterations: usize) -> Self {
        Self {
            delta_t_inc: 1.6,
            alpha_dec: 0.7,
            n_min: 0,
            ..Self::open_qmin_defaults(delta_t, force_cutoff, max_iterations)
        }
    }

    /// Retuned again for the matched-physics landscape (`a_eff, b_landau,
    /// c_landau, k_r` set to open-Qmin's own defaults under the mapping in
    /// `mol_field_3d.rs`'s module header): `volterra_tuned` above was tuned
    /// on volterra's pre-cubic-term landscape, a different energy surface,
    /// so it need not stay optimal on this one. The identical
    /// sweep procedure (`examples/sweep_fire_params_matched.rs`), pushed as
    /// far past its own swept ranges as the matching open-Qmin sweep was,
    /// found the CPU
    /// sweep's own plateau near `delta_t_inc=3.5, alpha_dec=0.99` (10 steps
    /// at the literal `1e-3` target). Every point with `alpha_dec` pushed
    /// up near open-Qmin's own `alpha_start=0.99` (`2.2` through `3.5`) sits
    /// close enough to a chaotic bifurcation in FIRE's own adaptive
    /// timestep rule: `alpha` barely decaying keeps the dynamics
    /// inertia-dominated, closer to conservative MD for far longer, and
    /// conservative MD is exponentially sensitive to rounding. The
    /// GPU reduction's run-to-run atomic accumulation order (unfixed on
    /// real hardware) therefore flips the outcome of the N=8 tight-tolerance
    /// GPU-vs-CPU correctness check between repeated runs of the *same*
    /// binary (`2.2` passed on one run, failed the next five, CPU/GPU
    /// iteration counts one apart either way, 2-4e-9 against the 1e-9
    /// tolerance). A correctness check that nondeterministically passes
    /// checks nothing. Holding `alpha_dec=0.7` fixed at `volterra_tuned`'s
    /// own value (proven stable at N=8 across six repeated device runs,
    /// agreement ~1e-16 every time) and pushing only `delta_t_inc` stays
    /// stable up to at least `3.0`; `delta_t_inc=2.5` passed the N=8 check
    /// on six repeated device runs with that same ~1e-16 margin and is used
    /// here: 16 steps at the literal `1e-3` target (matched physics needs
    /// no scale-matching
    /// construction), against `volterra_tuned`'s own 20 and the untuned
    /// baseline's 56, across the same four seeds.
    pub fn matched_tuned(delta_t: f64, force_cutoff: f64, max_iterations: usize) -> Self {
        Self {
            delta_t_inc: 2.5,
            alpha_dec: 0.7,
            n_min: 0,
            ..Self::open_qmin_defaults(delta_t, force_cutoff, max_iterations)
        }
    }
}

/// Mutable FIRE integration state, kept across steps.
pub struct FireState {
    pub v: QField3D,
    /// The velocity mix owed from the previous iteration, `1 - alpha` and
    /// `alpha * scaling`, applied by the next position pass, which
    /// needs no pass of its own. Both are zero on a reset, as zeroing `v` requires.
    pub mix_v: f64,
    pub mix_f: f64,
    pub delta_t: f64,
    pub alpha: f64,
    pub n_since_negative_power: i32,
    pub iterations: usize,
    pub force_max: f64,
    pub power: f64,
    pub scaling: f64,
}

impl FireState {
    pub fn new(q: &QField3D, params: &FireParams) -> Self {
        Self {
            v: QField3D::zeros(q.nx, q.ny, q.nz, q.dx),
            mix_v: 1.0,
            mix_f: 0.0,
            delta_t: params.delta_t,
            alpha: params.alpha_start,
            n_since_negative_power: 0,
            iterations: 0,
            force_max: f64::INFINITY,
            power: 0.0,
            scaling: 0.0,
        }
    }
}

/// The result of a `fire_minimize_3d_par` run.
pub struct FireResult {
    pub q: QField3D,
    pub iterations: usize,
    pub force_max: f64,
    pub converged: bool,
}

#[inline]
fn dot5(a: &[f64; 5], b: &[f64; 5]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4]
}

/// open-Qmin's own residual quantity, `sqrt(sum_i |f_i|^2) / N`, applied to
/// any force-shaped field (the RHS/molecular field for Euler, or the FIRE
/// force). Exposed so every integrator in a comparison is scored against the
/// identical stopping quantity described in `BENCHMARKS.md`.
pub fn force_max_metric(f: &QField3D) -> f64 {
    let n = f.len();
    let sum_sq: f64 = f.q.par_iter().map(|fk| dot5(fk, fk)).sum();
    sum_sq.sqrt() / (n as f64)
}

/// The coefficients of one velocity-Verlet position update, with the
/// previous iteration's deferred velocity mix.
struct Kick {
    dt: f64,
    half_dt: f64,
    half_dt2: f64,
    mix_v: f64,
    mix_f: f64,
}

impl Kick {
    /// The previous iteration's velocity mix, the position update and the first
    /// half-kick on one slab. The mix is deferred to here so it shares this
    /// update's reads of `v` and `f`. Both mix coefficients are zero on a
    /// reset, as zeroing the velocity requires.
    #[inline]
    fn advance(&self, q: &mut [[f64; 5]], v: &mut [[f64; 5]], f: &[[f64; 5]]) {
        for ((qk, vk), fk) in q.iter_mut().zip(v.iter_mut()).zip(f) {
            for c in 0..5 {
                let vm = self.mix_v * vk[c] + self.mix_f * fk[c];
                qk[c] += self.dt * vm + self.half_dt2 * fk[c];
                vk[c] = vm + self.half_dt * fk[c];
            }
        }
    }
}

/// One velocity-Verlet step over the whole grid in a single sweep, returning
/// `[sum |f|^2, sum |v|^2, sum f.v]` at the new configuration.
///
/// The grid is cut into chunks of consecutive x-slabs, one task each, and
/// every slab into y-blocks of rows ([`y_blocks`]). A chunk takes one y-block
/// at a time through all its slabs. The position update runs one slab ahead
/// of the force: block rows of slab `i + 1` are advanced, then the force on
/// the same rows of slab `i` is evaluated, which needs the advanced slabs
/// `i - 1`, `i` and `i + 1`, and the second half-kick and the three
/// reductions follow on those rows while they are in cache. Each iteration so
/// streams `q`, `v` and `f` through memory about once. Separate passes for
/// the update, the force and the kick stream them three times.
///
/// Sites another block or chunk reads before its owner reaches them are
/// advanced first, in a pass of their own: the first and last slab of every
/// chunk and, with more than one y-block, the first and last row of every
/// block.
///
/// The reductions are summed per block row range of each slab and those
/// partial sums in a fixed order, so the result does not depend on the
/// number of chunks or threads.
fn fire_sweep(
    q: &mut QField3D,
    v: &mut QField3D,
    f: &mut QField3D,
    kick: &Kick,
    coeffs: &FieldCoeffs,
) -> [f64; 3] {
    let (nx, ny, nz) = (q.nx, q.ny, q.nz);
    let len = ny * nz;
    let chunks = slab_chunks(nx, ny, nz);
    let blocks = y_blocks(ny, nz);
    let (qp, vp, fp) = (
        SharedPtr(q.q.as_mut_ptr()),
        SharedPtr(v.q.as_mut_ptr()),
        SharedPtr(f.q.as_mut_ptr()),
    );
    // SAFETY (all three): `advance` touches rows `j0..j1` of slab `i` of q, v
    // and f only, sites of this task's chunk that no other task touches in
    // this phase.
    let advance = |i: usize, j0: usize, j1: usize| unsafe {
        let (start, n) = (i * len + j0 * nz, (j1 - j0) * nz);
        kick.advance(
            qp.range_mut(start, n),
            vp.range_mut(start, n),
            fp.range(start, n),
        );
    };
    // Rows of a block that phase 1 does not advance.
    let inner = |j0: usize, j1: usize| {
        if blocks == 1 {
            (j0, j1)
        } else {
            (j0 + 1, (j1 - 1).max(j0 + 1))
        }
    };

    // Phase 1: chunk-boundary slabs and block-boundary rows.
    for_each_chunk(chunks, |c| {
        let (s, e) = chunk_range(nx, chunks, c);
        for i in s..e {
            if i == s || i + 1 == e {
                advance(i, 0, ny);
            } else if blocks > 1 {
                for b in 0..blocks {
                    let (j0, j1) = block_rows(ny, blocks, b);
                    let (r0, r1) = inner(j0, j1);
                    advance(i, j0, r0);
                    advance(i, r1, j1);
                }
            }
        }
    });

    // Phase 2: per block, inner rows advanced one slab ahead of the force.
    let mut sums = vec![[0.0_f64; 3]; nx * blocks];
    let sums_ptr = sums.as_mut_ptr() as usize;
    let half_dt = kick.half_dt;
    for_each_chunk(chunks, |c| {
        let (s, e) = chunk_range(nx, chunks, c);
        for b in 0..blocks {
            let (j0, j1) = block_rows(ny, blocks, b);
            let (r0, r1) = inner(j0, j1);
            for i in s..e {
                if i + 2 < e {
                    advance(i + 1, r0, r1);
                }
                let (im, ip) = ((i + nx - 1) % nx, (i + 1) % nx);
                // SAFETY: every q row read here is advanced already and no
                // task writes it again in this phase. Rows of slabs
                // `i - 1..=i + 1` in this block are advanced by phase 1 or
                // above. The rows `j0 - 1` and `j1` outside the block are
                // block-boundary rows (phase 1) or, with one block, inside it.
                // Rows `j0..j1` of slab `i` of v and f are this chunk's and
                // `advance` is done with them. `sums[b * nx + i]` belongs to
                // this chunk.
                let (vs, fs, acc) = unsafe {
                    let (start, n) = (i * len + j0 * nz, (j1 - j0) * nz);
                    (
                        vp.range_mut(start, n),
                        fp.range_mut(start, n),
                        &mut *(sums_ptr as *mut [f64; 3]).add(b * nx + i),
                    )
                };
                let row = |slab: usize, j: usize| unsafe { qp.range(slab * len + j * nz, nz) };
                let (mut f2, mut v2, mut pw) = (0.0_f64, 0.0_f64, 0.0_f64);
                let base = j0 * nz;
                for_each_row_site(
                    j0,
                    j1,
                    nz,
                    |j| {
                        let jp = if j + 1 == ny { 0 } else { j + 1 };
                        let jm = if j == 0 { ny - 1 } else { j - 1 };
                        [row(ip, j), row(im, j), row(i, jp), row(i, jm), row(i, j)]
                    },
                    |k, qk, nb| {
                        let h = coeffs.site(qk, nb);
                        let vk = &mut vs[k - base];
                        let (mut a, mut bb, mut d) = (0.0_f64, 0.0_f64, 0.0_f64);
                        for c in 0..5 {
                            vk[c] += half_dt * h[c];
                            a += h[c] * h[c];
                            bb += vk[c] * vk[c];
                            d += h[c] * vk[c];
                        }
                        fs[k - base] = h;
                        f2 += a;
                        v2 += bb;
                        pw += d;
                    },
                );
                *acc = [f2, v2, pw];
            }
        }
    });

    sums.iter()
        .fold([0.0; 3], |t, s| [t[0] + s[0], t[1] + s[1], t[2] + s[2]])
}

/// One FIRE iteration: velocity-Verlet against `beris_edwards_rhs_3d_par_dry`,
/// then the FIRE velocity mix and adaptive-timestep rule.
///
/// `f` has the force at `q` on entry and is updated in place to the force
/// at the new `q` on return. Returns the updated `force_max` (open-Qmin's
/// `sqrt(sum|f|^2)/N` quantity, evaluated at the new `q`).
pub fn fire_step_3d_par(
    q: &mut QField3D,
    f: &mut QField3D,
    state: &mut FireState,
    params: &FireParams,
    p: &ActiveNematicParams3D,
    t: f64,
) -> f64 {
    let n = q.len();
    let dt = state.delta_t;
    assert_eq!(f.q.len(), n, "f must match q's grid");
    assert_eq!(state.v.q.len(), n, "v must match q's grid");
    let kick = Kick {
        dt,
        half_dt: 0.5 * dt,
        half_dt2: 0.5 * dt * dt,
        mix_v: state.mix_v,
        mix_f: state.mix_f,
    };
    let coeffs = FieldCoeffs::new(p, t, p.gamma_r, q.dx);
    let [force_norm, velocity_norm, power] = fire_sweep(q, &mut state.v, f, &kick, &coeffs);

    let force_max = force_norm.sqrt() / (n as f64);
    let scaling = if force_norm > 0.0 {
        (velocity_norm / force_norm).sqrt()
    } else {
        0.0
    };

    // FIRE velocity mix: v = (1 - alpha) v + alpha * scaling * f.
    // Recorded: the next iteration's position pass folds it
    // in. Nothing between here and there reads `v`, and a run that stops here
    // returns `q`, which the mix does not touch.
    state.mix_v = 1.0 - state.alpha;
    state.mix_f = state.alpha * scaling;

    // adaptive deltaT / alpha, open-Qmin's Power-sign rule.
    state.iterations += 1;
    if power > 0.0 && state.iterations % 500 != 0 {
        if state.n_since_negative_power > params.n_min {
            state.delta_t = (state.delta_t * params.delta_t_inc).min(params.delta_t_max);
            state.alpha = (state.alpha * params.alpha_dec).max(params.alpha_min);
        }
        state.n_since_negative_power += 1;
    } else {
        state.n_since_negative_power = 0;
        state.delta_t = (state.delta_t * params.delta_t_dec).max(params.delta_t_min);
        state.alpha = params.alpha_start;
        // A reset zeroes `v` after the mix; zero coefficients express that in
        // the deferred mix.
        state.mix_v = 0.0;
        state.mix_f = 0.0;
    }

    state.force_max = force_max;
    state.power = power;
    state.scaling = scaling;
    force_max
}

/// Minimise `q0` under the passive dry Beris–Edwards molecular field via
/// FIRE, stopping when `force_max <= params.force_cutoff` or
/// `params.max_iterations` is reached (whichever comes first). Always runs
/// at least one iteration, matching open-Qmin's `minimize()`.
pub fn fire_minimize_3d_par(
    q0: &QField3D,
    p: &ActiveNematicParams3D,
    params: &FireParams,
    t: f64,
) -> FireResult {
    let mut q = q0.clone();
    let mut f = beris_edwards_rhs_3d_par_dry(&q, p, t);
    let mut state = FireState::new(&q, params);

    // The iterations run on a rayon worker, so each sweep's chunks go to the
    // worker's own queue. Called from outside the pool, every sweep would
    // otherwise inject its jobs and park the calling thread until they finish.
    crate::par_gate::on_sized_pool(max_slab_chunks(q.nx), || {
        loop {
            let force_max = fire_step_3d_par(&mut q, &mut f, &mut state, params, p, t);
            if state.iterations >= params.max_iterations || force_max <= params.force_cutoff {
                break;
            }
        }
    });

    FireResult {
        q,
        iterations: state.iterations,
        force_max: state.force_max,
        converged: state.force_max <= params.force_cutoff,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fire_reduces_uniform_bulk_force_below_cutoff() {
        // Uniform director along z, S offset from equilibrium: purely bulk
        // dynamics (Laplacian is exactly zero on a uniform field). This
        // exercises the FIRE machinery without depending on the elastic term.
        let mut p = ActiveNematicParams3D::default_test();
        p.nx = 4;
        p.ny = 4;
        p.nz = 4;
        p.zeta_eff = 0.0;
        p.noise_amp = 0.0;

        let s = 0.1_f64; // away from equilibrium S0
        let q0 = QField3D::uniform(p.nx, p.ny, p.nz, p.dx, [-s / 3.0, 0.0, 0.0, -s / 3.0, 0.0]);

        let params = FireParams::open_qmin_defaults(0.005, 1e-6, 2000);
        let result = fire_minimize_3d_par(&q0, &p, &params, 0.0);
        assert!(
            result.converged,
            "FIRE did not converge: force_max={}",
            result.force_max
        );
    }

    /// The fused, chunked and y-blocked sweep against the three separate passes
    /// it replaces, on a grid with several chunks and two y-blocks.
    #[test]
    fn fused_sweep_matches_separate_passes() {
        let (nx, ny, nz) = (11, 70, 64);
        assert!(crate::mol_field_3d::y_blocks(ny, nz) > 1);
        let mut p = ActiveNematicParams3D::default_test();
        p.zeta_eff = 0.0;
        p.b_landau = -2.12;
        let q0 = QField3D::random_perturbation(nx, ny, nz, 1.0, 0.2, 9);
        let params = FireParams::matched_tuned(0.005, 0.0, 6);

        let mut q = q0.clone();
        let mut f = beris_edwards_rhs_3d_par_dry(&q, &p, 0.0);
        let mut state = FireState::new(&q, &params);

        let mut qr = q0.clone();
        let mut fr = beris_edwards_rhs_3d_par_dry(&qr, &p, 0.0);
        let mut vr = QField3D::zeros(nx, ny, nz, 1.0);
        let (mut mix_v, mut mix_f) = (state.mix_v, state.mix_f);

        for _ in 0..6 {
            let dt = state.delta_t;
            let alpha = state.alpha;
            fire_step_3d_par(&mut q, &mut f, &mut state, &params, &p, 0.0);

            for k in 0..qr.len() {
                for c in 0..5 {
                    let vm = mix_v * vr.q[k][c] + mix_f * fr.q[k][c];
                    qr.q[k][c] += dt * vm + 0.5 * dt * dt * fr.q[k][c];
                    vr.q[k][c] = vm + 0.5 * dt * fr.q[k][c];
                }
            }
            fr = beris_edwards_rhs_3d_par_dry(&qr, &p, 0.0);
            let (mut fs, mut vs) = (0.0, 0.0);
            for k in 0..qr.len() {
                for c in 0..5 {
                    vr.q[k][c] += 0.5 * dt * fr.q[k][c];
                    fs += fr.q[k][c] * fr.q[k][c];
                    vs += vr.q[k][c] * vr.q[k][c];
                }
            }
            let fm = fs.sqrt() / qr.len() as f64;
            assert!(
                (fm - state.force_max).abs() <= 1e-12 * fm,
                "{fm} vs {}",
                state.force_max
            );
            (mix_v, mix_f) = (1.0 - alpha, alpha * (vs / fs).sqrt());
            if state.mix_v == 0.0 {
                (mix_v, mix_f) = (0.0, 0.0);
            }
        }
        let max_diff = |a: &QField3D, b: &QField3D| {
            a.q.iter()
                .zip(&b.q)
                .flat_map(|(x, y)| x.iter().zip(y).map(|(u, w)| (u - w).abs()))
                .fold(0.0_f64, f64::max)
        };
        assert!(
            max_diff(&q, &qr) < 1e-12,
            "q differs by {}",
            max_diff(&q, &qr)
        );
        assert!(
            max_diff(&f, &fr) < 1e-10,
            "f differs by {}",
            max_diff(&f, &fr)
        );
        assert!(
            max_diff(&state.v, &vr) < 1e-12,
            "v differs by {}",
            max_diff(&state.v, &vr)
        );
    }
}
