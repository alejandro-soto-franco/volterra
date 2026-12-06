#![allow(clippy::needless_range_loop)]
//! Molecular field and co-rotation term for 3D active nematics.
//!
//! ## Molecular field
//! H = K_r nabla^2 Q - a_eff Q - 2c Tr(Q^2) Q - 3b [Q^2 - Tr(Q^2)/3 I] + H_mag(t)
//! where a_eff = a_landau - zeta_eff/2 = (a - zeta_eff/2), hence (zeta_eff/2 - a) = -a_eff.
//!
//! H_mag(t) = chi_a * b0^2 * [b_hat(t) otimes b_hat(t) - I/3]
//! where b_hat(t) = (cos(omega_b t), sin(omega_b t), 0).
//! chi_a = mu_0 * Delta_chi / 2. Gamma_r is NOT applied here;
//! it is applied once in beris_edwards_rhs_3d.
//!
//! ## Cubic bulk term, derivation
//!
//! The bulk free energy density is `f = (a_eff/2) Tr(Q^2) + b Tr(Q^3) +
//! (c/2) (Tr(Q^2))^2` (matching open-Qmin's raw convention `a Tr(Q^2) + b
//! Tr(Q^3) + c (Tr(Q^2))^2` term for term: `a_eff = 2a`, `c_landau = 2c`,
//! `b_landau = b`, verified by substitution -- both conventions give the
//! identical equilibrium condition below). `H = -delta f / delta Q`, the
//! variational derivative restricted to the traceless-symmetric subspace Q
//! lives in.
//!
//! For the quadratic and quartic terms this restriction is free: the
//! ordinary matrix-calculus gradient of any function of `Q` alone (`2Q` for
//! `Tr(Q^2)`, `4 Tr(Q^2) Q` for `(Tr(Q^2))^2`) is already traceless whenever
//! `Q` is, since both are proportional to `Q` itself.
//!
//! `Tr(Q^3)` does not have this property. The unconstrained matrix-calculus
//! gradient of `Tr(Q^3)` is `3 Q^2`, and `Q^2` is generally **not**
//! traceless even when `Q` is (`Tr(Q^2) != 0`). The physical variation `dQ`
//! is constrained to the traceless-symmetric subspace. The molecular
//! field is the projection of the unconstrained gradient onto that
//! subspace: subtract the trace part,
//! `3 Q^2 - (1/3) Tr(3 Q^2) I = 3 Q^2 - Tr(Q^2) I`. With the free energy's
//! `b Tr(Q^3)` term this gives
//!
//! ```text
//! H_cubic = -b [3 Q^2 - Tr(Q^2) I] = -3b Q^2 + b Tr(Q^2) I
//! ```
//!
//! Restricted to the 5 independent components `[q11, q12, q13, q22, q23]`
//! (`q33 = -(q11+q22)`), with `Q^2` entries `qq11 = q11^2+q12^2+q13^2`,
//! `qq12 = q11 q12 + q12 q22 + q13 q23`, `qq13 = q11 q13 + q12 q23 + q13
//! q33`, `qq22 = q12^2+q22^2+q23^2`, `qq23 = q12 q13 + q22 q23 + q23 q33`:
//!
//! ```text
//! H_cubic[q11] = -3b*qq11 + b*Tr(Q^2)
//! H_cubic[q12] = -3b*qq12
//! H_cubic[q13] = -3b*qq13
//! H_cubic[q22] = -3b*qq22 + b*Tr(Q^2)
//! H_cubic[q23] = -3b*qq23
//! ```
//!
//! (`H_cubic[q33] = -3b*qq33 + b*Tr(Q^2)`, implied, sums to zero with the
//! two stored diagonal entries: tracelessness is exact by construction, not
//! approximate.)
//!
//! Setting `b_landau = 0` removes this term identically (every line above
//! is multiplied through by `b`). Every result measured before this term
//! existed is reproduced exactly, bit for bit.
//!
//! Validated against the closed-form uniaxial equilibrium
//! (`volterra-solver/tests/test_cubic_bulk_equilibrium.rs`): for `Q =
//! S(nn - I/3)`, `Tr(Q^2) = (2/3)S^2`, `Tr(Q^3) = (2/9)S^3`, hence `dF/dS = 0`
//! gives `3 a_eff + 3 b_landau S + 4 c_landau S^2 = 0`, matched against
//! open-Qmin's own equilibrium condition (`inc/qTensorFunctions.h`'s
//! `derivativeTrQ3`, evaluated directly at the uniaxial point) under the
//! `a_eff=2a, b_landau=b, c_landau=2c` mapping above: both give the
//! identical quadratic `6a + 3bM + 8cM^2 = 0` in the standard order
//! parameter `M`, confirming the two codes' bulk equilibria agree exactly
//! once their `(a,b,c)` are matched this way.
//!
//! ## Co-rotation tensor (FULL nonlinear Beris–Edwards form)
//! S_ij = xi(D_ik Q_kj + Q_ik D_kj) - 2 xi Q_ij (Q_kl D_kl) + Omega_ik Q_kj - Q_ik Omega_kj
//!
//! The nonlinear term -2 xi Q Tr(Q*D) keeps Q within eigenvalue bounds [-1/3, 2/3].
//! Do NOT replace with -(2/3)Tr(DQ)I -- that form is incorrect (Ball 2010).

use std::sync::Mutex;

use nalgebra::SMatrix;
use rayon::prelude::*;
use volterra_core::ActiveNematicParams3D;
use volterra_core::{QField3D, VelocityField3D};

/// Cubic bulk contribution to the molecular field, `H_cubic = -3b Q^2 + b
/// Tr(Q^2) I`, restricted to the 5 independent components. See this module's
/// header for the derivation (the traceless-projected variation of `b
/// Tr(Q^3)`). `b_landau = 0.0` returns exactly `[0.0; 5]`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cubic_bulk_term(
    q11: f64,
    q12: f64,
    q13: f64,
    q22: f64,
    q23: f64,
    q33: f64,
    tr_q2: f64,
    b_landau: f64,
) -> [f64; 5] {
    if b_landau == 0.0 {
        return [0.0; 5];
    }
    let qq11 = q11 * q11 + q12 * q12 + q13 * q13;
    let qq12 = q11 * q12 + q12 * q22 + q13 * q23;
    let qq13 = q11 * q13 + q12 * q23 + q13 * q33;
    let qq22 = q12 * q12 + q22 * q22 + q23 * q23;
    let qq23 = q12 * q13 + q22 * q23 + q23 * q33;
    [
        -3.0 * b_landau * qq11 + b_landau * tr_q2,
        -3.0 * b_landau * qq12,
        -3.0 * b_landau * qq13,
        -3.0 * b_landau * qq22 + b_landau * tr_q2,
        -3.0 * b_landau * qq23,
    ]
}

/// The traceless rank-two term an external field contributes to the molecular
/// field: `coefficient * amplitude^2 * [d (x) d - I/3]`, with the direction `d`
/// rotating in the xy plane at `omega` and static along x when `omega` is zero.
///
/// The magnetic and the electric couplings have the same form, differing only in
/// which coefficient and amplitude they use: both are quadratic in a field and
/// both prefer a director along it (or across it, where the anisotropy is
/// negative). One function serves both.
///
/// A zero amplitude returns zeros. A run with neither field set is unchanged
/// to the last bit by the electric term's existence.
#[inline]
fn external_field_term(coefficient: f64, amplitude: f64, omega: f64, t: f64) -> [f64; 5] {
    let a2 = coefficient * amplitude * amplitude;
    if a2 == 0.0 {
        return [0.0; 5];
    }
    let c = (omega * t).cos();
    let s = (omega * t).sin();
    [
        a2 * (c * c - 1.0 / 3.0),
        a2 * c * s,
        0.0,
        a2 * (s * s - 1.0 / 3.0),
        0.0,
    ]
}

/// The magnetic and electric contributions summed, in the 5-component packing.
#[inline]
fn field_term(p: &ActiveNematicParams3D, t: f64) -> [f64; 5] {
    let m = external_field_term(p.chi_a, p.b0, p.omega_b, t);
    let e = external_field_term(p.epsilon_a, p.e0, p.omega_e, t);
    [
        m[0] + e[0],
        m[1] + e[1],
        m[2] + e[2],
        m[3] + e[3],
        m[4] + e[4],
    ]
}

/// The site-independent constants of `scale * H`, the dry molecular field
/// scaled by `scale` (`gamma_r` for the Beris–Edwards right-hand side).
#[derive(Clone, Copy)]
pub(crate) struct FieldCoeffs {
    a_eff: f64,
    c: f64,
    b_landau: f64,
    k_r: f64,
    inv_dx2: f64,
    scale: f64,
    h_mag: [f64; 5],
}

impl FieldCoeffs {
    pub(crate) fn new(p: &ActiveNematicParams3D, t: f64, scale: f64, dx: f64) -> Self {
        Self {
            a_eff: p.a_eff(),
            c: p.c_landau,
            b_landau: p.b_landau,
            k_r: p.k_r,
            inv_dx2: 1.0 / (dx * dx),
            scale,
            h_mag: field_term(p, t),
        }
    }

    /// `scale * H` at one site from its value and its six neighbours, in the
    /// order `+x, -x, +y, -y, +z, -z`. The arithmetic is that of
    /// [`molecular_field_3d_par_into`] operation for operation.
    #[inline(always)]
    pub(crate) fn site(&self, qk: [f64; 5], nb: [&[f64; 5]; 6]) -> [f64; 5] {
        let [q11, q12, q13, q22, q23] = qk;
        let q33 = -(q11 + q22);
        let tr_q2 = q11 * q11 + q22 * q22 + q33 * q33 + 2.0 * (q12 * q12 + q13 * q13 + q23 * q23);
        let bulk = -self.a_eff - 2.0 * self.c * tr_q2;
        let h_cubic = cubic_bulk_term(q11, q12, q13, q22, q23, q33, tr_q2, self.b_landau);
        let mut h = [0.0_f64; 5];
        for comp in 0..5 {
            let lap =
                (nb[0][comp] + nb[1][comp] + nb[2][comp] + nb[3][comp] + nb[4][comp] + nb[5][comp]
                    - 6.0 * qk[comp])
                    * self.inv_dx2;
            h[comp] =
                self.scale * (self.k_r * lap + bulk * qk[comp] + h_cubic[comp] + self.h_mag[comp]);
        }
        h
    }
}

/// Visit every site of rows `j0..j1` of one x-slab with its six-point
/// neighbourhood. `rows(j)` returns the rows (each `nz` sites) that row `j`
/// reads: `[+x, -x, +y, -y, centre]`. The callback receives the in-slab index
/// `j * nz + l`, the site value and its neighbours in the order
/// `+x, -x, +y, -y, +z, -z`. The z direction is periodic within the row.
///
/// Walking rows avoids decoding a flat index into `(i, j, l)`, which costs a
/// handful of integer divisions per site and dominated the serial kernels.
#[inline(always)]
pub(crate) fn for_each_row_site<'a, R, F>(
    j0: usize,
    j1: usize,
    nz: usize,
    mut rows: R,
    mut visit: F,
) where
    R: FnMut(usize) -> [&'a [[f64; 5]]; 5],
    F: FnMut(usize, [f64; 5], [&[f64; 5]; 6]),
{
    for j in j0..j1 {
        let [ra, rb, rp, rm, row] = rows(j);
        let (ra, rb, rp, rm, row) = (&ra[..nz], &rb[..nz], &rp[..nz], &rm[..nz], &row[..nz]);
        let r = j * nz;
        for l in 0..nz {
            let lp = if l + 1 == nz { 0 } else { l + 1 };
            let lm = if l == 0 { nz - 1 } else { l - 1 };
            visit(
                r + l,
                row[l],
                [&ra[l], &rb[l], &rp[l], &rm[l], &row[lp], &row[lm]],
            );
        }
    }
}

/// Visit every site of one x-slab (`ny * nz` sites) with its periodic
/// six-point neighbourhood, as [`for_each_row_site`]. `below`, `cur` and
/// `above` are the slabs at `x - 1`, `x` and `x + 1`.
#[inline(always)]
pub(crate) fn for_each_slab_site<F>(
    below: &[[f64; 5]],
    cur: &[[f64; 5]],
    above: &[[f64; 5]],
    ny: usize,
    nz: usize,
    visit: F,
) where
    F: FnMut(usize, [f64; 5], [&[f64; 5]; 6]),
{
    fn row(s: &[[f64; 5]], j: usize, nz: usize) -> &[[f64; 5]] {
        &s[j * nz..(j + 1) * nz]
    }
    for_each_row_site(
        0,
        ny,
        nz,
        |j| {
            let jp = if j + 1 == ny { 0 } else { j + 1 };
            let jm = if j == 0 { ny - 1 } else { j - 1 };
            [
                row(above, j, nz),
                row(below, j, nz),
                row(cur, jp, nz),
                row(cur, jm, nz),
                row(cur, j, nz),
            ]
        },
        visit,
    );
}

/// Sites per y-block of the cache-blocked 3D sweeps. A sweep walks a block
/// of rows through every slab of its chunk before moving to the next block,
/// so the few slabs' worth of rows it keeps live stay in cache. At `100^3`
/// a whole slab is one block. At `200^3` a slab of 40,000 sites per field
/// overflows a core's share of L3 and is cut into three blocks.
pub(crate) const BLOCK_SITES: usize = 4_096;

/// Number of y-blocks a slab of `ny` rows of `nz` sites is cut into.
pub(crate) fn y_blocks(ny: usize, nz: usize) -> usize {
    ny.div_ceil((BLOCK_SITES / nz).max(1)).max(1)
}

/// The row range `[j0, j1)` of y-block `b` out of `blocks`.
#[inline]
pub(crate) fn block_rows(ny: usize, blocks: usize, b: usize) -> (usize, usize) {
    (b * ny / blocks, (b + 1) * ny / blocks)
}

/// Grids with fewer sites than this run the 3D slab kernels on the calling
/// thread. Below it a rayon fork and join per pass costs more than the
/// arithmetic it spreads (measured on a 16-core Zen 4: serial wins at
/// `20^3` and parallel at `30^3`). `FD_FORCE_PARALLEL` and `FD_FORCE_SERIAL`
/// override it as for the 2D kernels.
pub(crate) const PAR_THRESHOLD_3D: usize = 4_000;

/// Number of x-slab chunks the 3D slab kernels split a grid into, `1` for a
/// serial run. One chunk per worker thread, capped at the physical core count
/// (the second hardware thread of a core adds only contention to a
/// bandwidth-bound sweep) and at one chunk per three slabs, since each chunk
/// boundary costs extra traffic.
pub(crate) fn slab_chunks(nx: usize, ny: usize, nz: usize) -> usize {
    if !crate::par_gate::use_parallel_sites(nx * ny * nz, PAR_THRESHOLD_3D) {
        return 1;
    }
    rayon::current_num_threads().min(max_slab_chunks(nx))
}

/// The most chunks [`slab_chunks`] cuts `nx` slabs into on any pool.
pub(crate) fn max_slab_chunks(nx: usize) -> usize {
    crate::par_gate::physical_cores().min(nx / 3).max(1)
}

/// The x-slab range `[start, end)` of chunk `c` out of `chunks`.
#[inline]
pub(crate) fn chunk_range(nx: usize, chunks: usize, c: usize) -> (usize, usize) {
    (c * nx / chunks, (c + 1) * nx / chunks)
}

/// A raw pointer that rayon tasks may share. Every use writes or reads a
/// range no other task touches at the same time; each call site states why.
#[derive(Clone, Copy)]
pub(crate) struct SharedPtr(pub(crate) *mut [f64; 5]);
// SAFETY: the pointer is only dereferenced over disjoint ranges per task, as
// argued at each use.
unsafe impl Send for SharedPtr {}
unsafe impl Sync for SharedPtr {}

impl SharedPtr {
    /// Slab `i` (`len` sites) as a shared slice.
    ///
    /// # Safety
    /// No task may write slab `i` while the slice lives.
    #[inline]
    pub(crate) unsafe fn slab<'a>(self, i: usize, len: usize) -> &'a [[f64; 5]] {
        unsafe { std::slice::from_raw_parts(self.0.add(i * len), len) }
    }

    /// Sites `start..start + n` as a shared slice.
    ///
    /// # Safety
    /// No task may write the range while the slice lives.
    #[inline]
    pub(crate) unsafe fn range<'a>(self, start: usize, n: usize) -> &'a [[f64; 5]] {
        unsafe { std::slice::from_raw_parts(self.0.add(start), n) }
    }

    /// Sites `start..start + n` as an exclusive slice.
    ///
    /// # Safety
    /// No other reference to the range may exist while the slice lives.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn range_mut<'a>(self, start: usize, n: usize) -> &'a mut [[f64; 5]] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), n) }
    }

    /// Slab `i` (`len` sites) as an exclusive slice.
    ///
    /// # Safety
    /// No other reference to slab `i` may exist while the slice lives.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slab_mut<'a>(self, i: usize, len: usize) -> &'a mut [[f64; 5]] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(i * len), len) }
    }
}

/// Run `body(c)` for every chunk `0..chunks`, on rayon when there is more
/// than one.
#[inline]
pub(crate) fn for_each_chunk<F: Fn(usize) + Sync + Send>(chunks: usize, body: F) {
    if chunks == 1 {
        body(0);
    } else {
        (0..chunks).into_par_iter().for_each(body);
    }
}

/// `scale * H` over the whole grid into `out`, slab by slab. Bit-identical
/// to [`molecular_field_3d_par_into`].
pub(crate) fn field_into_slabs(q: &QField3D, coeffs: &FieldCoeffs, out: &mut QField3D) {
    let (nx, ny, nz) = (q.nx, q.ny, q.nz);
    let len = ny * nz;
    let chunks = slab_chunks(nx, ny, nz);
    let out_ptr = SharedPtr(out.q.as_mut_ptr());
    let q_data = &q.q;
    for_each_chunk(chunks, |c| {
        let (s, e) = chunk_range(nx, chunks, c);
        for i in s..e {
            let im = (i + nx - 1) % nx;
            let ip = (i + 1) % nx;
            // SAFETY: chunks partition the slabs, so slab `i` of `out` is
            // written by this task alone.
            let o = unsafe { out_ptr.slab_mut(i, len) };
            for_each_slab_site(
                &q_data[im * len..(im + 1) * len],
                &q_data[i * len..(i + 1) * len],
                &q_data[ip * len..(ip + 1) * len],
                ny,
                nz,
                |k, qk, nb| o[k] = coeffs.site(qk, nb),
            );
        }
    });
}

/// Compute the active molecular field H at each vertex.
///
/// Returns a QField3D with the same dimensions as `q`.
///
/// The molecular field is:
/// ```text
/// H = K_r * nabla^2 Q - a_eff * Q - 2c * Tr(Q^2) * Q + H_mag(t)
/// ```
/// where a_eff = a_landau - zeta_eff/2 and Tr(Q^2) is evaluated with q33 = -(q11+q22).
/// Gamma_r is NOT applied here; it is applied once in beris_edwards_rhs_3d.
pub fn molecular_field_3d(q: &QField3D, p: &ActiveNematicParams3D, t: f64) -> QField3D {
    let a_eff = p.a_eff();
    let c = p.c_landau;
    let b_landau = p.b_landau;
    let k_r = p.k_r;

    let lap = q.laplacian();

    // Magnetic torque: H_mag = chi_a * b0^2 * [b_hat otimes b_hat - I/3]
    // b_hat(t) = (cos(omega_b*t), sin(omega_b*t), 0)
    // 5-component form: [H11, H12, H13, H22, H23]
    // External fields, magnetic and electric, the same for every vertex.
    let h_mag = field_term(p, t);

    let mut out = QField3D::zeros(q.nx, q.ny, q.nz, q.dx);
    for k in 0..q.len() {
        let [q11, q12, q13, q22, q23] = q.q[k];
        let q33 = -(q11 + q22);
        let tr_q2 = q11 * q11 + q22 * q22 + q33 * q33 + 2.0 * (q12 * q12 + q13 * q13 + q23 * q23);
        let h_cubic = cubic_bulk_term(q11, q12, q13, q22, q23, q33, tr_q2, b_landau);
        for comp in 0..5 {
            out.q[k][comp] = k_r * lap.q[k][comp] + (-a_eff) * q.q[k][comp]
                - 2.0 * c * tr_q2 * q.q[k][comp]
                + h_cubic[comp]
                + h_mag[comp];
        }
    }
    out
}

/// Parallel molecular field computation with fused Laplacian stencil.
///
/// Computes the active molecular field H at each vertex using a single
/// parallel pass that inlines the 6-point Laplacian stencil with the
/// bulk Landau–de Gennes terms. Avoids allocating an intermediate
/// Laplacian field.
pub fn molecular_field_3d_par(q: &QField3D, p: &ActiveNematicParams3D, t: f64) -> QField3D {
    let mut out = QField3D::zeros(q.nx, q.ny, q.nz, q.dx);
    field_into_slabs(q, &FieldCoeffs::new(p, t, 1.0, q.dx), &mut out);
    out
}

/// `scale * H` written into an existing buffer, allocating nothing.
///
/// [`molecular_field_3d_par`] returns a fresh `QField3D`, a 40 MB
/// allocation per call at `N = 100`. Called once per FIRE iteration, and
/// followed by a second full pass and a second allocation to apply `gamma_r`,
/// that dominated the CPU minimiser: the pages are new mappings every time, so
/// each iteration faults them in again, and page faults serialise where the
/// arithmetic does not. Passing `scale = gamma_r` here gives the dry
/// Beris–Edwards right-hand side in one pass with no allocation at all.
///
/// `out` must already have `q`'s dimensions.
pub fn molecular_field_3d_par_into(
    q: &QField3D,
    p: &ActiveNematicParams3D,
    t: f64,
    scale: f64,
    out: &mut QField3D,
) {
    assert_eq!(out.q.len(), q.q.len(), "out must match q's grid");
    field_into_slabs(q, &FieldCoeffs::new(p, t, scale, q.dx), out);
}

/// The site-independent constants of the fused Euler update, pre-scaled by
/// `dt * gamma_r`.
struct EulerCoeffs {
    a_eff: f64,
    c_ldg: f64,
    b_landau: f64,
    dt_gr: f64,
    elastic_coeff: f64,
    dt_hmag: [f64; 5],
}

impl EulerCoeffs {
    /// The updated value of one site from its value and its six neighbours,
    /// in the order `+x, -x, +y, -y, +z, -z`.
    #[inline(always)]
    fn site(&self, qk: [f64; 5], nb: [&[f64; 5]; 6]) -> [f64; 5] {
        let [q11, q12, q13, q22, q23] = qk;
        let q33 = -(q11 + q22);
        let tr_q2 = q11 * q11 + q22 * q22 + q33 * q33 + 2.0 * (q12 * q12 + q13 * q13 + q23 * q23);
        // Bulk LdG: dt * gamma_r * (-a_eff - 2c Tr(Q^2))
        let dt_bulk = self.dt_gr * (-self.a_eff - 2.0 * self.c_ldg * tr_q2);

        // Cubic bulk term is not proportional to q_ij (unlike the a/c
        // terms above). It cannot fold into the self-coefficient
        // `sc` below; it is added as its own dt*gamma_r-scaled term.
        // Zero cost when b_landau == 0.0 (`cubic_bulk_term` short-circuits).
        let h_cubic = cubic_bulk_term(q11, q12, q13, q22, q23, q33, tr_q2, self.b_landau);

        // Combined self-coefficient:
        // q_new[c] = q[c] * (1 + dt_bulk - 6*elastic_coeff)
        //          + elastic_coeff * sum_neighbours + dt_cubic[c] + dt_hmag[c]
        let sc = 1.0 + dt_bulk - 6.0 * self.elastic_coeff;
        let mut out = [0.0_f64; 5];
        for c in 0..5 {
            out[c] = qk[c] * sc
                + self.elastic_coeff
                    * (nb[0][c] + nb[1][c] + nb[2][c] + nb[3][c] + nb[4][c] + nb[5][c])
                + self.dt_gr * h_cubic[c]
                + self.dt_hmag[c];
        }
        out
    }
}

/// Scratch for [`euler_step_fused_par`], kept between calls so a step
/// allocates nothing. A call that finds it in use by another thread
/// allocates its own.
static EULER_SCRATCH: Mutex<Vec<[f64; 5]>> = Mutex::new(Vec::new());

/// Fused Euler step: computes the molecular field and applies the Euler
/// update `Q <- Q + dt * gamma_r * H` in a single pass, in place.
///
/// Combines the Laplacian stencil, bulk Landau–de Gennes terms, magnetic
/// torque, and time integration into one kernel per vertex. The grid is cut
/// into chunks of consecutive x-slabs, one task each, and every slab into
/// y-blocks of rows ([`y_blocks`]). A chunk takes one y-block at a time
/// through all its slabs: it computes the block's rows of slab `i` into a
/// buffer and writes those of slab `i - 1` back once slab `i` no longer needs
/// their old values. The field is read and written once per step and no
/// field-sized buffer is allocated.
///
/// Old values that another chunk or block reads after their owner has
/// written them are copied aside first: the first and last slab of every
/// chunk and, with more than one y-block, the first and last row of every
/// block.
pub fn euler_step_fused_par(q: &mut QField3D, p: &ActiveNematicParams3D, t: f64) {
    if slab_chunks(q.nx, q.ny, q.nz) == 1 {
        euler_sweep(q, p, t);
    } else {
        crate::par_gate::on_sized_pool(max_slab_chunks(q.nx), || euler_sweep(q, p, t));
    }
}

/// The body of [`euler_step_fused_par`], on whatever pool it is called from.
fn euler_sweep(q: &mut QField3D, p: &ActiveNematicParams3D, t: f64) {
    let dt_gr = p.dt * p.gamma_r;
    let h_mag = field_term(p, t);
    let coeffs = EulerCoeffs {
        a_eff: p.a_eff(),
        c_ldg: p.c_landau,
        b_landau: p.b_landau,
        dt_gr,
        elastic_coeff: dt_gr * p.k_r * (1.0 / (q.dx * q.dx)),
        dt_hmag: h_mag.map(|h| dt_gr * h),
    };

    let (nx, ny, nz) = (q.nx, q.ny, q.nz);
    let len = ny * nz;
    let chunks = slab_chunks(nx, ny, nz);
    let blocks = y_blocks(ny, nz);
    let block_len = ny.div_ceil(blocks) * nz;
    // Per chunk: two slab copies, two block buffers and, with more than one
    // block, a copy of the first and last row of every block of every slab.
    let row_copies = |c: usize| {
        let (s, e) = chunk_range(nx, chunks, c);
        if blocks > 1 {
            (e - s) * blocks * 2 * nz
        } else {
            0
        }
    };
    let mut base = Vec::with_capacity(chunks + 1);
    base.push(0);
    for c in 0..chunks {
        base.push(base[c] + 2 * len + 2 * block_len + row_copies(c));
    }

    let mut guard = EULER_SCRATCH.try_lock();
    let mut local = Vec::new();
    let scratch: &mut Vec<[f64; 5]> = match guard {
        Ok(ref mut g) => g,
        Err(_) => &mut local,
    };
    if scratch.len() < base[chunks] {
        scratch.resize(base[chunks], [0.0; 5]);
    }
    let (qp, sp) = (SharedPtr(q.q.as_mut_ptr()), SharedPtr(scratch.as_mut_ptr()));
    let slab_copy = |c: usize, which: usize| base[c] + which * len;
    let buf = |c: usize, i: usize| base[c] + 2 * len + (i % 2) * block_len;
    let row_copy = |c: usize, i: usize, b: usize, which: usize| {
        let s = chunk_range(nx, chunks, c).0;
        base[c] + 2 * len + 2 * block_len + (((i - s) * blocks + b) * 2 + which) * nz
    };

    // Phase 1: copy aside the old values read out of order.
    for_each_chunk(chunks, |c| {
        let (s, e) = chunk_range(nx, chunks, c);
        // SAFETY: the scratch regions written are this chunk's; q is only
        // read in this phase.
        unsafe {
            sp.range_mut(slab_copy(c, 0), len)
                .copy_from_slice(qp.slab(s, len));
            sp.range_mut(slab_copy(c, 1), len)
                .copy_from_slice(qp.slab(e - 1, len));
            if blocks > 1 {
                for i in s..e {
                    for b in 0..blocks {
                        let (j0, j1) = block_rows(ny, blocks, b);
                        for (which, j) in [(0, j0), (1, j1 - 1)] {
                            sp.range_mut(row_copy(c, i, b, which), nz)
                                .copy_from_slice(qp.range(i * len + j * nz, nz));
                        }
                    }
                }
            }
        }
    });

    // Phase 2: each chunk updates its slabs in place, block by block, one slab
    // behind.
    for_each_chunk(chunks, |c| {
        let (s, e) = chunk_range(nx, chunks, c);
        let (prev, next) = ((c + chunks - 1) % chunks, (c + 1) % chunks);
        // SAFETY (all reads below): the neighbouring chunks' slab copies and
        // this chunk's row copies are written only in phase 1. Rows of q read
        // directly still hold their old values: rows `j0..j1` of slab `i - 1`
        // are written back only after this block of slab `i` is computed,
        // slabs `i` and `i + 1` of this block later still, and rows outside
        // the block come from the row copies when there is more than one
        // block. The buffers are this chunk's.
        let row = |at: usize| unsafe { sp.range(at, nz) };
        let qrow = |slab: usize, j: usize| unsafe { qp.range(slab * len + j * nz, nz) };
        for b in 0..blocks {
            let (j0, j1) = block_rows(ny, blocks, b);
            let n = (j1 - j0) * nz;
            let (bn, bp) = ((b + 1) % blocks, (b + blocks - 1) % blocks);
            for i in s..e {
                let out = unsafe { sp.range_mut(buf(c, i), n) };
                for_each_row_site(
                    j0,
                    j1,
                    nz,
                    |j| {
                        let below = if i == s {
                            row(slab_copy(prev, 1) + j * nz)
                        } else {
                            qrow(i - 1, j)
                        };
                        let above = if i + 1 == e {
                            row(slab_copy(next, 0) + j * nz)
                        } else {
                            qrow(i + 1, j)
                        };
                        let yp = if blocks > 1 && j + 1 == j1 {
                            row(row_copy(c, i, bn, 0))
                        } else {
                            qrow(i, if j + 1 == ny { 0 } else { j + 1 })
                        };
                        let ym = if blocks > 1 && j == j0 {
                            row(row_copy(c, i, bp, 1))
                        } else {
                            qrow(i, if j == 0 { ny - 1 } else { j - 1 })
                        };
                        [above, below, yp, ym, qrow(i, j)]
                    },
                    |k, qk, nb| out[k - j0 * nz] = coeffs.site(qk, nb),
                );
                if i > s {
                    // SAFETY: rows `j0..j1` of slab `i - 1` are this chunk's
                    // and no longer read.
                    unsafe {
                        qp.range_mut((i - 1) * len + j0 * nz, n)
                            .copy_from_slice(sp.range(buf(c, i - 1), n));
                    }
                }
            }
            // SAFETY: as above, for slab `e - 1`.
            unsafe {
                qp.range_mut((e - 1) * len + j0 * nz, n)
                    .copy_from_slice(sp.range(buf(c, e - 1), n));
            }
        }
    });
}

/// Compute the co-rotation tensor S(D, Omega, Q) at each vertex.
///
/// Uses the full nonlinear Beris–Edwards form:
/// ```text
/// S = xi*(D*Q + Q*D) - 2*xi*Tr(Q*D)*Q + Omega*Q - Q*Omega
/// ```
///
/// `xi` is the flow-alignment parameter (ActiveNematicParams3D.lambda field).
///
/// The nonlinear term -2*xi*Tr(Q*D)*Q is required to maintain the traceless
/// constraint on Q under flow. Do NOT substitute -(2/3)*Tr(D*Q)*I.
pub fn co_rotation_3d(vel: &VelocityField3D, q: &QField3D, xi: f64) -> QField3D {
    let mut out = QField3D::zeros(q.nx, q.ny, q.nz, q.dx);

    for k in 0..q.len() {
        let qm = q.embed_matrix3(k);
        let (d_arr, omega_arr) = vel.velocity_gradient_at(k);

        let d = SMatrix::<f64, 3, 3>::from_fn(|r, c| d_arr[r][c]);
        // `velocity_gradient_at` puts the derivative index first, `omega_ab =
        // (d_a u_b - d_b u_a)/2`. The corotation `Omega Q - Q Omega` needs the
        // vorticity tensor `Omega_ab = (d_b u_a - d_a u_b)/2`, its transpose:
        // with it the director turns with a rigid rotation.
        let omega = SMatrix::<f64, 3, 3>::from_fn(|r, c| omega_arr[c][r]);

        // Tr(Q . D) = trace of matrix product Q*D
        let tr_qd = (qm * d).trace();

        // S = xi*(D*Q + Q*D) - 2*xi*Tr(Q*D)*Q + Omega*Q - Q*Omega
        let s = xi * (d * qm + qm * d) - 2.0 * xi * tr_qd * qm + omega * qm - qm * omega;

        // Extract the 5 independent upper-triangle components
        // [s11, s12, s13, s22, s23] (s is symmetric traceless)
        out.q[k] = [s[(0, 0)], s[(0, 1)], s[(0, 2)], s[(1, 1)], s[(1, 2)]];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use volterra_core::ActiveNematicParams3D;
    use volterra_core::{QField3D, VelocityField3D};

    #[test]
    fn test_molecular_field_uniform_no_mag() {
        let p = ActiveNematicParams3D::default_test();
        let q = QField3D::uniform(4, 4, 4, 1.0, [0.1, 0.0, 0.0, -0.05, 0.0]);
        let h = molecular_field_3d(&q, &p, 0.0);
        let lap = q.laplacian();
        for k in 0..q.len() {
            for c in 0..5 {
                assert!(lap.q[k][c].abs() < 1e-10);
            }
        }
        assert_eq!(h.len(), q.len());
    }

    #[test]
    fn test_co_rotation_traceless() {
        let p = ActiveNematicParams3D::default_test();
        let q = QField3D::uniform(4, 4, 4, 1.0, [0.2, 0.05, -0.03, -0.1, 0.02]);
        let mut vel = VelocityField3D::zeros(4, 4, 4, 1.0);
        for k in 0..vel.u.len() {
            vel.u[k] = [0.1, 0.0, 0.0];
        }
        let s = co_rotation_3d(&vel, &q, p.lambda);
        for k in 0..s.len() {
            let m = s.embed_matrix3(k);
            let tr = m[(0, 0)] + m[(1, 1)] + m[(2, 2)];
            assert!(
                tr.abs() < 1e-10,
                "S(W,Q) must be traceless at vertex {}, got trace={}",
                k,
                tr
            );
        }
    }

    /// A rigid rotation `u = w e_z x r` turns the director with the flow: for
    /// `n = e_x`, `Q = q (nn - I/3)`, the corotation gives `dQ_xy/dt = q w`
    /// (the director turns from `e_x` towards `e_y`). Strain is zero. The
    /// flow-alignment terms vanish whatever `xi` is.
    #[test]
    fn co_rotation_turns_the_director_with_a_rigid_rotation() {
        let (n, w, q) = (8, 0.3, 0.5);
        let mut vel = VelocityField3D::zeros(n, n, n, 1.0);
        let c = (n / 2) as f64;
        for i in 0..n {
            for j in 0..n {
                for l in 0..n {
                    let k = vel.idx(i, j, l);
                    vel.u[k] = [-w * (j as f64 - c), w * (i as f64 - c), 0.0];
                }
            }
        }
        let t = 1.0 / 3.0;
        let qf = QField3D::uniform(n, n, n, 1.0, [q * (1.0 - t), 0.0, 0.0, -q * t, 0.0]);
        let s = co_rotation_3d(&vel, &qf, 0.7);
        let k = qf.idx(n / 2, n / 2, n / 2);
        assert!(
            (s.q[k][1] - q * w).abs() < 1e-12,
            "dQ_xy/dt = {}, expected {}",
            s.q[k][1],
            q * w
        );
        assert!(s.q[k][0].abs() < 1e-12 && s.q[k][3].abs() < 1e-12);
    }

    #[test]
    fn test_co_rotation_zero_for_zero_q() {
        let p = ActiveNematicParams3D::default_test();
        let q = QField3D::zeros(4, 4, 4, 1.0);
        let vel = VelocityField3D::uniform(4, 4, 4, 1.0, [1.0, 0.5, 0.2]);
        let s = co_rotation_3d(&vel, &q, p.lambda);
        for k in 0..s.len() {
            for c in 0..5 {
                assert!(s.q[k][c].abs() < 1e-10);
            }
        }
    }

    /// The in-place, chunked and y-blocked Euler step against the formula
    /// evaluated into a fresh field, on a grid with several chunks and two
    /// y-blocks, and the slab-walking field against the serial reference on
    /// a grid with three different sizes.
    #[test]
    fn slab_kernels_match_references() {
        let (nx, ny, nz) = (11, 70, 64);
        assert!(y_blocks(ny, nz) > 1);
        let mut p = ActiveNematicParams3D::default_test();
        p.b_landau = -2.12;
        p.b0 = 0.3;
        p.dt = 0.001;
        let q0 = QField3D::random_perturbation(nx, ny, nz, 1.0, 0.2, 5);
        let h = molecular_field_3d(&q0, &p, 0.3);
        let mut q = q0.clone();
        euler_step_fused_par(&mut q, &p, 0.3);
        let mut worst = 0.0_f64;
        for k in 0..q.len() {
            for c in 0..5 {
                let want = q0.q[k][c] + p.dt * p.gamma_r * h.q[k][c];
                worst = worst.max((q.q[k][c] - want).abs());
            }
        }
        assert!(worst < 1e-12, "Euler step differs by {worst}");

        let q = QField3D::random_perturbation(9, 7, 5, 1.0, 0.2, 3);
        let serial = molecular_field_3d(&q, &p, 0.1);
        let slab = super::molecular_field_3d_par(&q, &p, 0.1);
        for k in 0..q.len() {
            for c in 0..5 {
                assert!((serial.q[k][c] - slab.q[k][c]).abs() < 1e-12);
            }
        }
    }
}
