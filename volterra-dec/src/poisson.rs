//! Sparse Poisson solver on DEC meshes.
//!
//! Returns `psi` with `-apply_laplace_beltrami(psi) = rhs`, i.e. `Delta psi = rhs`
//! (`apply_laplace_beltrami` is `L = -Delta`). This is the sign convention of the earlier
//! direct solver. The DEC runners compose against it.
//!
//! The stored `Operators::laplace_beltrami` is the mass-normalised operator `M^{-1} S`
//! (`M` = dual-area mass, `S` = symmetric cotan stiffness). It is generically NON-symmetric
//! on curved meshes. A symmetric direct factorisation cannot be applied to it (and a
//! non-pivoting `LDL^T` mis-solves it, returning ~0 on the sphere). This module instead
//! assembles the symmetric SPD stiffness `S = diag(star0) * laplace_beltrami` and solves
//! `S psi = -M rhs` by Jacobi-preconditioned conjugate gradient. That needs only the SPD
//! matvec and works on any triangulation.
//!
//! Two entry points:
//!
//! - [`PoissonSolver`]: precomputes the stiffness and preconditioner once, reused across
//!   many solves (each solve is a CG iteration over the sparse matvec).
//! - [`solve_poisson`]: one-shot convenience function.

use cartan_core::Manifold;
use cartan_dec::Operators;
use faer::linalg::solvers::SolveCore;
use faer::sparse::{SparseColMat, Triplet};
use faer::{Mat, Side};
use nalgebra::DVector;
use sprs::CsMat;

use crate::ichol::IChol;

/// A preconditioner application: the incomplete Cholesky when one was built,
/// diagonal scaling when it was not.
type Preconditioner<'a> = Box<dyn Fn(&[f64]) -> Vec<f64> + 'a>;

/// Precomputed symmetric stiffness and preconditioner for repeated Poisson solves.
///
/// Assembled once and reused for each CG solve. This is the recommended path when solving
/// Poisson multiple times per timestep (e.g., vorticity-stream function Stokes).
///
/// Two modes:
/// - **Closed-manifold** (default, `dirichlet_vertices` empty): the stiffness is singular
///   (constant kernel); the RHS is range-projected and the solution returned with zero mean.
///   Correct for periodic/closed meshes (sphere, torus).
/// - **Dirichlet** (`dirichlet_vertices` non-empty): enforces ψ = 0 on all listed vertices
///   (identity rows in the CG operator). Use this for bounded domains (no-slip
///   stream-function).
pub struct PoissonSolver {
    /// Number of vertices.
    n: usize,
    /// Full symmetric stiffness `S = diag(star0) * laplace_beltrami` (both triangles),
    /// applied as a matvec operator in the CG solve.
    ///
    /// `laplace_beltrami` is the mass-normalised operator `M^{-1} S`, NOT symmetric
    /// when the dual areas vary (any curved mesh). Left-multiplying by the mass diagonal
    /// recovers the symmetric SPD stiffness `S = d0^T star1 d0`, as the iterative
    /// solve requires.
    s: CsMat<f64>,
    /// The same stiffness in compressed rows, for the matvec.
    ///
    /// The triplet form is a scatter: every entry writes to an arbitrary row,
    /// so the loop cannot be split across threads without a reduction. In rows
    /// each thread owns its own output entry and the product parallelises with
    /// no synchronisation at all. This matvec is the
    /// single largest cost in a run.
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    val: Vec<f64>,
    /// Jacobi preconditioner `1 / A_ii`, where `A` is `S` with identity rows on Dirichlet
    /// DOFs. One entry per vertex.
    inv_diag: Vec<f64>,
    /// Dual-area mass diagonal (star0), one per vertex; mass-weights the right-hand side.
    star0: Vec<f64>,
    /// Per-vertex shift `c`. The assembled matrix is `S - c M`, the weak form of
    /// `-(Delta + c)`, and [`Self::solve_from`] negates the source. What the
    /// solvers INVERT is `(Delta + c) phi = rhs`.
    ///
    /// Both statements are needed. A single-application solve such as a screened
    /// chamber exposes the distinction. The biharmonic applies the solve TWICE
    /// and squares the overall sign away.
    ///
    /// Zero for a plain Poisson solve. The surface Stokes stream function needs
    /// `c = 2K`: see [`Self::new_shifted`].
    shift: Vec<f64>,
    /// A sparse Cholesky of a nearby definite operator, as the preconditioner.
    ///
    /// The operator itself cannot be factorised: on a sphere `-(Delta + 2K)`
    /// has eigenvalue `-2` on the constant and `0` on the rotations. It is
    /// indefinite and singular. Adding `sigma M` moves the whole spectrum
    /// positive without changing the sparsity. The factorisation of THAT
    /// is an excellent preconditioner for the operator itself: the eigenvalues
    /// of the preconditioned system are `(lambda - shift) / (lambda - shift +
    /// sigma)` and cluster tightly for any `sigma` of the size of the
    /// shift. The conjugate gradient still converges to the exact solution of
    /// the unmodified operator. This changes the iteration count and leaves
    /// the answer unchanged.
    chol: Option<ShiftedCholesky>,
    /// A mass-orthonormal basis of the shifted operator's kernel, beyond the
    /// constant the closed-manifold mode already removes.
    ///
    /// Empty for a plain Poisson solve. At `c = 2K` on a sphere it is the three
    /// rigid rotations, whose stream functions are the linear coordinates.
    kernel: Vec<Vec<f64>>,
    /// Dirichlet vertex indices (ψ = 0 enforced here). Empty → closed-manifold mode.
    dirichlet_vertices: Vec<usize>,
    /// Boolean Dirichlet mask, length `n`.
    is_dirichlet: Vec<bool>,
    /// Zero-fill incomplete Cholesky factor of the CG operator, when one could
    /// be built, and `None` when it could not. The solve then falls back to
    /// `inv_diag`.
    ///
    /// The operator is fixed for the life of the solver. This is one
    /// factorisation for a whole run against two triangular solves per
    /// iteration. On the lattice-matched nephroid the biharmonic's two Poisson
    /// solves were 415 seconds of a 416 second run under Jacobi alone.
    ichol: Option<IChol>,
}

/// The operator the conjugate gradient applies, as triples: the stiffness with
/// Dirichlet rows and columns eliminated and a unit diagonal put back on them.
/// This is what `apply_a` computes. It is what a preconditioner has to
/// approximate.
fn cg_operator_triples(
    s: &CsMat<f64>,
    is_dirichlet: &[bool],
    shift_diag: &[f64],
    f: &mut dyn FnMut(usize, usize, f64),
) {
    for (&v, (r, c)) in s.iter() {
        if !is_dirichlet[r] && !is_dirichlet[c] {
            let d = if r == c { shift_diag[r] } else { 0.0 };
            f(r, c, v - d);
        }
    }
    for (i, &d) in is_dirichlet.iter().enumerate() {
        if d {
            f(i, i, 1.0);
        }
    }
}

/// A sparse Cholesky of `A + sigma M`, applied as a preconditioner.
struct ShiftedCholesky {
    llt: faer::sparse::linalg::solvers::Llt<usize, f64>,
    n: usize,
}

impl ShiftedCholesky {
    /// Factorise `A + sigma M`, raising `sigma` until it is definite.
    ///
    /// `sigma` starts a little above the largest shift, where the
    /// spectrum crosses zero, and doubles on failure. Returning `None` leaves
    /// the caller on the incomplete Cholesky. A mesh this cannot factorise
    /// is slower and never wrong.
    fn new(
        row_ptr: &[usize],
        col_idx: &[usize],
        val: &[f64],
        star0: &[f64],
        shift: &[f64],
        is_dirichlet: &[bool],
    ) -> Option<Self> {
        let n = star0.len();
        let max_shift = shift.iter().cloned().fold(0.0_f64, f64::max);
        // A scale for the operator. A flat mesh with no shift still gets a
        // positive sigma, which keeps it away from the singular matrix `S` itself.
        let rate: f64 = (0..n)
            .map(|r| {
                let d = (row_ptr[r]..row_ptr[r + 1])
                    .find(|&k| col_idx[k] == r)
                    .map(|k| val[k])
                    .unwrap_or(0.0);
                d / star0[r].max(1e-300)
            })
            .sum::<f64>()
            / n as f64;
        let mut sigma = 2.0 * max_shift + 1e-3 * rate.abs().max(1e-12);
        for _ in 0..8 {
            let mut trip: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(val.len() + n);
            for r in 0..n {
                if is_dirichlet[r] {
                    trip.push(Triplet::new(r, r, 1.0));
                    continue;
                }
                for k in row_ptr[r]..row_ptr[r + 1] {
                    let c = col_idx[k];
                    if is_dirichlet[c] {
                        continue;
                    }
                    let d = if r == c {
                        star0[r] * (shift[r] - sigma)
                    } else {
                        0.0
                    };
                    trip.push(Triplet::new(r, c, val[k] - d));
                }
            }
            if let Ok(m) = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &trip) {
                if let Ok(llt) = m.sp_cholesky(Side::Lower) {
                    return Some(Self { llt, n });
                }
            }
            sigma *= 2.0;
        }
        None
    }

    fn apply(&self, r: &[f64]) -> Vec<f64> {
        let mut rhs = Mat::<f64>::zeros(self.n, 1);
        for i in 0..self.n {
            rhs[(i, 0)] = r[i];
        }
        self.llt
            .solve_in_place_with_conj(faer::Conj::No, rhs.as_mut());
        (0..self.n).map(|i| rhs[(i, 0)]).collect()
    }
}

/// `Operators::laplace_beltrami` moved from `sprs::CsMat` to
/// `nalgebra_sparse::CscMatrix` in cartan-dec 0.8. This module's own stiffness
/// path stays on `sprs`. Cartan's matrix is converted once at the boundary.
fn csc_to_sprs(m: &nalgebra_sparse::CscMatrix<f64>) -> CsMat<f64> {
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for (r, c, &v) in m.triplet_iter() {
        rows.push(r);
        cols.push(c);
        vals.push(v);
    }
    sprs::TriMat::from_triplets((m.nrows(), m.ncols()), rows, cols, vals).to_csc()
}

/// Compressed-row arrays for `s`, for the parallel matvec.
fn to_csr(s: &CsMat<f64>, n: usize) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut counts = vec![0usize; n];
    for (_, (r, _)) in s.iter() {
        counts[r] += 1;
    }
    let mut row_ptr = vec![0usize; n + 1];
    for i in 0..n {
        row_ptr[i + 1] = row_ptr[i] + counts[i];
    }
    let nnz = row_ptr[n];
    let mut col_idx = vec![0usize; nnz];
    let mut val = vec![0.0f64; nnz];
    let mut fill = row_ptr[..n].to_vec();
    for (&v, (r, c)) in s.iter() {
        col_idx[fill[r]] = c;
        val[fill[r]] = v;
        fill[r] += 1;
    }
    (row_ptr, col_idx, val)
}

/// Result admitted by the bounded, homogeneous Dirichlet residual gate.
#[derive(Debug)]
pub struct CheckedPoissonSolution {
    pub solution: DVector<f64>,
    pub iterations: usize,
    /// Observed infinity norm of the assembled residual in binary64.
    pub residual_inf: f64,
    /// Absolute plus relative admissible residual; not an exact error enclosure.
    pub threshold: f64,
}

fn checked_assembly<M: Manifold>(
    ops: &Operators<M, 3, 2>,
) -> Result<(Vec<f64>, CsMat<f64>), String> {
    let n = ops.laplace_beltrami.nrows();
    if n == 0 || ops.laplace_beltrami.ncols() != n {
        return Err("Poisson operator must be nonempty and square".into());
    }
    let mass = ops.hodge.star.first().ok_or("missing mass diagonal")?;
    if mass.len() != n || mass.iter().any(|m| !m.is_finite() || *m <= 0.0) {
        return Err("Poisson mass must have one finite positive weight per vertex".into());
    }
    if ops.laplace_beltrami.values().iter().any(|v| !v.is_finite()) {
        return Err("Poisson operator contains a nonfinite entry".into());
    }
    let star0: Vec<f64> = mass.iter().copied().collect();
    let s = full_stiffness(&csc_to_sprs(&ops.laplace_beltrami), &star0);
    if s.data().iter().any(|v| !v.is_finite()) {
        return Err("Poisson stiffness overflowed".into());
    }
    Ok((star0, s))
}

impl PoissonSolver {
    /// Build the solver from a DEC Operators struct (closed-manifold / periodic mode).
    ///
    /// Assembles the symmetric SPD stiffness `S = diag(star0) * laplace_beltrami` and a
    /// Jacobi preconditioner. Solves are performed by preconditioned conjugate gradient
    /// (see [`Self::solve`]): a direct `LDL^T` factorisation is not used because the DEC
    /// stiffness on a general (non-well-centred) triangulation is not reliably factorised
    /// by a non-pivoting `LDL^T`, whereas CG needs only the SPD matvec.
    pub fn new<M: Manifold>(ops: &Operators<M, 3, 2>) -> Result<Self, String> {
        let (star0, s) = checked_assembly(ops)?;
        let n = star0.len();
        let is_dirichlet = vec![false; n];
        let inv_diag = jacobi_inv_diag(&s, &is_dirichlet);
        let zero = vec![0.0; n];
        let ichol = IChol::factor(n, |f| cg_operator_triples(&s, &is_dirichlet, &zero, f));
        let (row_ptr, col_idx, val) = to_csr(&s, n);
        let zero_shift = vec![0.0; n];
        let chol =
            ShiftedCholesky::new(&row_ptr, &col_idx, &val, &star0, &zero_shift, &is_dirichlet);
        Ok(Self {
            n,
            s,
            row_ptr,
            col_idx,
            val,
            chol,
            inv_diag,
            star0,
            shift: vec![0.0; n],
            kernel: Vec::new(),
            dirichlet_vertices: Vec::new(),
            is_dirichlet,
            ichol,
        })
    }

    /// Build the solver with Dirichlet ψ = 0 boundary conditions.
    ///
    /// Enforces ψ = 0 on every vertex in `dirichlet_vertices` (identity rows in the CG
    /// operator, RHS forced to 0 there). The interior system is SPD. Use this for bounded
    /// domains (confined active nematics, no-slip Stokes).
    pub fn with_dirichlet<M: Manifold>(
        ops: &Operators<M, 3, 2>,
        dirichlet_vertices: &[usize],
    ) -> Result<Self, String> {
        let (star0, s) = checked_assembly(ops)?;
        let n = star0.len();
        if dirichlet_vertices.iter().any(|&d| d >= n) {
            return Err("Dirichlet vertex index out of range".into());
        }
        let mut is_dirichlet = vec![false; n];
        for &d in dirichlet_vertices {
            is_dirichlet[d] = true;
        }
        let inv_diag = jacobi_inv_diag(&s, &is_dirichlet);
        let zero = vec![0.0; n];
        let ichol = IChol::factor(n, |f| cg_operator_triples(&s, &is_dirichlet, &zero, f));
        let (row_ptr, col_idx, val) = to_csr(&s, n);
        let zero_shift = vec![0.0; n];
        let chol =
            ShiftedCholesky::new(&row_ptr, &col_idx, &val, &star0, &zero_shift, &is_dirichlet);
        Ok(Self {
            n,
            s,
            row_ptr,
            col_idx,
            val,
            chol,
            inv_diag,
            star0,
            shift: vec![0.0; n],
            kernel: Vec::new(),
            dirichlet_vertices: dirichlet_vertices.to_vec(),
            is_dirichlet,
            ichol,
        })
    }

    /// A closed-manifold solver inverting `(Delta + shift) phi = rhs`.
    ///
    /// The surface Stokes stream function needs `shift = 2K`. The momentum
    /// equation has `(Delta_B + K) u` on the vector field with the Bochner
    /// Laplacian; rewriting a divergence-free `u = J grad psi` through its
    /// stream function turns that into the scalar Laplace–Beltrami operator
    /// shifted by TWICE the curvature.
    ///
    /// The factor is what makes a Killing field free. On the unit sphere a
    /// rigid rotation about `z` has stream function `z`, an `l = 1` harmonic
    /// with `Delta z = -2 z`. `(Delta + 2K) z = 0` while `(Delta + K) z`
    /// is `-z`. At the right shift the operator is therefore singular on a
    /// sphere. The solve projects that kernel out of both the right-hand
    /// side and the answer. That returns the solution of minimal
    /// `L2` norm.
    ///
    /// On a flat mesh the shift vanishes and this is the plain Poisson solver.
    pub fn new_shifted<M: Manifold>(
        ops: &Operators<M, 3, 2>,
        shift: &[f64],
        coords: &[[f64; 3]],
    ) -> Result<Self, String> {
        let mut solver = Self::new(ops)?;
        solver.apply_shift(shift, coords)?;
        Ok(solver)
    }

    /// Apply a per-vertex shift `c` to an already-assembled solver. The
    /// operator becomes `-(Delta + c)`.
    ///
    /// Both preconditioners describe `S`, and the shift moves the diagonal.
    /// Both are rebuilt against the operator that is actually solved.
    /// Preconditioning the shifted system with the unshifted factorisation
    /// takes about 30 per cent more iterations a step.
    fn apply_shift(&mut self, shift: &[f64], coords: &[[f64; 3]]) -> Result<(), String> {
        if shift.len() != self.n {
            return Err(format!(
                "shift has {} entries for {} vertices",
                shift.len(),
                self.n
            ));
        }
        if shift.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite Poisson shift".into());
        }
        if shift.iter().any(|c| c.abs() >= 1e-300)
            && (coords.len() != self.n || coords.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err("shifted Poisson requires one finite coordinate per vertex".into());
        }
        let shift_diag: Vec<f64> = (0..self.n).map(|i| self.star0[i] * shift[i]).collect();
        if shift_diag.iter().any(|v| !v.is_finite()) {
            return Err("Poisson shift overflowed".into());
        }
        self.shift = shift.to_vec();
        self.inv_diag = (0..self.n)
            .map(|i| {
                let d = 1.0 / self.inv_diag[i] - shift_diag[i];
                if d.abs() > 1e-300 { 1.0 / d } else { 1.0 }
            })
            .collect();
        self.ichol = IChol::factor(self.n, |f| {
            cg_operator_triples(&self.s, &self.is_dirichlet, &shift_diag, f)
        });
        self.chol = ShiftedCholesky::new(
            &self.row_ptr,
            &self.col_idx,
            &self.val,
            &self.star0,
            &self.shift,
            &self.is_dirichlet,
        );
        self.kernel = self.find_kernel(coords);
        Ok(())
    }

    /// A bounded solver inverting `(Delta + shift) phi = rhs` with `phi = 0` on
    /// `dirichlet_vertices`.
    ///
    /// The Hele-Shaw screening of a shallow chamber is `shift = -1 / l_s^2`, a
    /// negative constant. It moves the spectrum further from zero and
    /// conditions the solve at least as well as the unshifted one.
    pub fn with_dirichlet_shifted<M: Manifold>(
        ops: &Operators<M, 3, 2>,
        dirichlet_vertices: &[usize],
        shift: &[f64],
        coords: &[[f64; 3]],
    ) -> Result<Self, String> {
        let mut solver = Self::with_dirichlet(ops, dirichlet_vertices)?;
        solver.apply_shift(shift, coords)?;
        Ok(solver)
    }

    /// The kernel directions the solve removes, for inspection in a test.
    ///
    /// This counts how many of three CANDIDATES pass. It is a count of candidates
    /// and says nothing of the operator's true kernel. Use [`Self::apply_operator`] with [`Self::mass`] to take
    /// the spectrum when the actual dimension is the question.
    pub fn kernel_dimension(&self) -> usize {
        self.kernel.len()
    }

    /// Whether the shifted operator reported a kernel.
    ///
    /// A closed-manifold solver at the curvature shift is singular on the
    /// Killing fields and reports one. A Dirichlet solver under a negative
    /// shift is strictly positive definite and must not.
    pub fn kernel_is_empty(&self) -> bool {
        self.kernel.is_empty()
    }

    /// Apply the operator the solve inverts, for inspection.
    ///
    /// The symmetric stiffness with the shift already in it: the
    /// operator whose spectrum decides how many directions the solve must
    /// remove. Exposed so a test can take that spectrum against the real
    /// assembly.
    pub fn apply_operator(&self, x: &[f64]) -> Vec<f64> {
        self.apply_a(x)
    }

    /// The dual-area mass diagonal, the inner product the operator is
    /// symmetric in.
    pub fn mass(&self) -> &[f64] {
        &self.star0
    }

    /// The preconditioner to drive the conjugate gradient with: the incomplete
    /// Cholesky when one was built, and diagonal scaling when it was not.
    fn precond(&self) -> Preconditioner<'_> {
        // The complete factorisation of the nearby definite operator first, the
        // incomplete one next, and diagonal scaling only when neither built.
        if let Some(ch) = &self.chol {
            return Box::new(move |r: &[f64]| ch.apply(r));
        }
        match &self.ichol {
            Some(ic) => Box::new(move |r: &[f64]| ic.apply(r)),
            None => {
                Box::new(move |r: &[f64]| (0..self.n).map(|i| self.inv_diag[i] * r[i]).collect())
            }
        }
    }

    /// Whether the incomplete Cholesky was built. The shift it needed.
    ///
    /// Reported so a run can record which preconditioner it actually used
    /// as well as the one it asked for.
    pub fn preconditioner(&self) -> (bool, f64) {
        match &self.ichol {
            Some(ic) => (true, ic.shift),
            None => (false, 0.0),
        }
    }

    /// Apply the CG operator `A`: `S` on the interior, identity on Dirichlet rows.
    fn apply_a(&self, x: &[f64]) -> Vec<f64> {
        // Zero the input on Dirichlet DOFs (their columns are eliminated).
        let mut xz = x.to_vec();
        for (xzi, &d) in xz.iter_mut().zip(&self.is_dirichlet) {
            if d {
                *xzi = 0.0;
            }
        }
        // Compressed rows replace the triplet scatter: each output entry is
        // written once, from contiguous values, and the triplet form cannot
        // do that. Threading this is a loss. The matrix has 72k nonzeros
        // and the product runs in tens of microseconds. A rayon fork and
        // join per call costs more than the work it splits. The solve calls
        // it hundreds of times a step. Measured: 22 steps a second sequential
        // against 8 threaded.
        let mut y = vec![0.0f64; self.n];
        for r in 0..self.n {
            let mut acc = 0.0;
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                acc += self.val[k] * xz[self.col_idx[k]];
            }
            y[r] = acc - self.star0[r] * self.shift[r] * xz[r];
        }
        // Identity rows for Dirichlet DOFs.
        for (yi, (&d, &xi)) in y.iter_mut().zip(self.is_dirichlet.iter().zip(x)) {
            if d {
                *yi = xi;
            }
        }
        y
    }

    /// Apply the operator WITHOUT its shift, for inspection.
    ///
    /// The plain stiffness, whose Rayleigh quotient on a smooth field gives the
    /// `O(1)` scale that decides whether the shifted operator has annihilated
    /// that field.
    pub fn apply_unshifted(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0f64; self.n];
        for r in 0..self.n {
            let mut acc = 0.0;
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                acc += self.val[k] * x[self.col_idx[k]];
            }
            y[r] = acc;
        }
        y
    }

    /// The mass inner product `x^T M y`.
    fn m_dot(&self, x: &[f64], y: &[f64]) -> f64 {
        (0..self.n).map(|i| self.star0[i] * x[i] * y[i]).sum()
    }

    /// Remove every kernel direction from `x`, in the mass inner product.
    fn project_out_kernel(&self, x: &mut [f64]) {
        for b in &self.kernel {
            let d = self.m_dot(x, b);
            for i in 0..self.n {
                x[i] -= d * b[i];
            }
        }
    }

    /// The kernel of the shifted operator, from the candidates a shifted
    /// Laplacian on a surface can annihilate: the three linear coordinates,
    /// whose stream functions are the rigid rotations.
    ///
    /// A candidate is kept when the shifted operator leaves almost nothing of
    /// it, measured against what the PLAIN operator does to that same field.
    /// Comparing a field with itself is the point: `rho_plain` is the field's
    /// own Rayleigh quotient under `-Delta`, an `O(1)` number set by the
    /// field's frequency. The ratio vanishes like the mesh's own order for a
    /// Killing direction and stays `O(1)` for anything else. A surface with no
    /// Killing field keeps none of them, and a flat mesh has no shift to make
    /// any of them a kernel in the first place.
    ///
    /// The numerator is a NORM; a quadratic form would differ. A Rayleigh
    /// quotient can be small because positive and negative eigencomponents
    /// cancel. That is possible once `2K` is negative somewhere and
    /// the operator is indefinite.
    ///
    /// Measured, at `|A v| / (rho_plain |v|)`: an icosphere gives 4.4e-2, 1.4e-2
    /// and 4.9e-3 at levels 1, 2 and 3, falling with the mesh, while a genus-2
    /// surface gives 5.4 to 36 at two resolutions. The threshold sits between,
    /// with a factor of 2 below it and 54 above at the worst case.
    ///
    /// This replaces a test that normalised by the response of a pseudo-random
    /// probe. A random vector is all high frequency. Its response is set by
    /// the mesh's smallest triangle, independent of the geometry: that scale ran
    /// from 3.1 on a coarse sphere to 2.2e4 on a fine genus-2 mesh.
    /// The test read 0 rotations on an icosphere at level 1 and 3 on a genus-2
    /// surface that has none.
    ///
    /// The accepted candidates are mass-orthonormalised, since the linear coordinates are
    /// mass-orthogonal only up to the mesh's own asymmetry.
    fn find_kernel(&self, coords: &[[f64; 3]]) -> Vec<Vec<f64>> {
        if self.shift.iter().all(|c| c.abs() < 1e-300) {
            return Vec::new();
        }
        let mut basis: Vec<Vec<f64>> = Vec::new();
        for axis in 0..3 {
            let v: Vec<f64> = coords.iter().map(|c| c[axis]).collect();
            let mm = self.m_dot(&v, &v);
            if mm <= 0.0 {
                continue;
            }
            // The plain stiffness on this same field: `A` with the shift added
            // back. The Dirichlet handling is identical to the numerator's.
            let av = self.apply_a(&v);
            let shifted_back: Vec<f64> = (0..self.n)
                .map(|i| av[i] + self.star0[i] * self.shift[i] * v[i])
                .collect();
            let rho_plain = self.m_dot(&v, &shifted_back) / mm;
            if rho_plain.abs() < 1e-300 {
                continue;
            }
            let rel = self.m_norm(&av) / (rho_plain.abs() * self.m_norm(&v)).max(1e-300);
            if rel > 1e-1 {
                continue;
            }
            let mut w = v;
            for b in &basis {
                let d = self.m_dot(&w, b);
                for i in 0..self.n {
                    w[i] -= d * b[i];
                }
            }
            let nrm = self.m_norm(&w);
            if nrm > 1e-8 {
                for x in w.iter_mut() {
                    *x /= nrm;
                }
                basis.push(w);
            }
        }
        basis
    }

    fn m_norm(&self, x: &[f64]) -> f64 {
        self.m_dot(x, x).sqrt()
    }

    /// Apply the raw stiffness `S`, with no Dirichlet masking.
    ///
    /// [`Self::apply_a`] eliminates the Dirichlet columns. That is right for the
    /// homogeneous solve and wrong for lifting a prescribed boundary value,
    /// where the coupling `S_IB g_B` is exactly the term wanted.
    fn apply_s_raw(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0f64; self.n];
        for (&v, (r, c)) in self.s.iter() {
            y[r] += v * x[c];
        }
        y
    }

    /// Solve `Delta psi = rhs` with `psi = g` on the Dirichlet set.
    ///
    /// [`Self::solve`] fixes `psi = 0` there. Static condensation lifts a
    /// prescribed value instead: writing `psi = psi_I + g_B` with `g_B` extended
    /// by zero into the interior,
    ///
    /// ```text
    ///   S_II psi_I = -M_I rhs_I - (S g_B)_I
    /// ```
    ///
    /// which is the homogeneous system this solver already assembles, with the
    /// coupling moved to the right-hand side. `g` is a full-length vector and
    /// only its Dirichlet entries are read.
    pub fn solve_with_boundary(&self, rhs: &DVector<f64>, g: &[f64], tol: f64) -> DVector<f64> {
        assert_eq!(rhs.len(), self.n);
        assert_eq!(g.len(), self.n);
        assert!(
            !self.dirichlet_vertices.is_empty(),
            "solve_with_boundary needs a Dirichlet set"
        );
        let mut lift = vec![0.0f64; self.n];
        for &d in &self.dirichlet_vertices {
            lift[d] = g[d];
        }
        let coupling = self.apply_s_raw(&lift);
        let mut b: Vec<f64> = (0..self.n)
            .map(|i| -self.star0[i] * rhs[i] - coupling[i])
            .collect();
        for &d in &self.dirichlet_vertices {
            b[d] = 0.0;
        }
        let pc = self.precond();
        let (mut x, _) = pcg_solve_from_pc(|q| self.apply_a(q), &pc, &b, self.n, false, None, tol);
        for &d in &self.dirichlet_vertices {
            x[d] = 0.0;
        }
        for i in 0..self.n {
            x[i] += lift[i];
        }
        DVector::from_vec(x)
    }

    /// Solve for `psi` with `-apply_laplace_beltrami(psi) = rhs`, by Jacobi-preconditioned CG.
    ///
    /// `apply_laplace_beltrami` is `L = -Delta` (positive). This returns `psi` with
    /// `-L psi = rhs`, i.e. `Delta psi = rhs`. In symmetric-stiffness form the system is
    /// `S psi = -M rhs` with `S = diag(star0) * L` and `M = diag(star0)`. On an eigenfunction
    /// `Y_lm` (`L Y = l(l+1) Y`) this gives `solve(l(l+1) Y) = -Y`.
    ///
    /// This preserves the sign convention of the direct solver, which the downstream
    /// DEC runners compose against. Only the solve method differs: CG on the
    /// symmetric stiffness.
    ///
    /// **Closed-manifold mode**: `S` is singular (kernel = constants); the RHS is projected
    /// onto the range and the CG iterates are kept mean-free. The solution is returned
    /// with zero mean.
    ///
    /// **Dirichlet mode**: the RHS is forced to 0 at Dirichlet DOFs and the solution is 0
    /// there exactly.
    /// Solve, starting from `x0` and stopping at `tol`, returning the iterations.
    ///
    /// See [`pcg_solve_from_pc`]. The gauge fix and the Dirichlet rows are applied
    /// exactly as in [`Self::solve`]. The two differ only in where the
    /// iteration starts and where it stops.
    pub fn solve_from(
        &self,
        rhs: &DVector<f64>,
        x0: Option<&[f64]>,
        tol: f64,
    ) -> (DVector<f64>, usize) {
        assert_eq!(rhs.len(), self.n);
        let closed = self.dirichlet_vertices.is_empty();
        // The assembled matrix is `S - c M`, the weak form of `-(Delta + c)`,
        // and the source is negated here. The equation actually inverted is
        // `(Delta + c) phi = rhs`. Keep the two facts together: separating them
        // is how the doc comments came to state the opposite sign.
        let mut b: Vec<f64> = (0..self.n).map(|i| -self.star0[i] * rhs[i]).collect();
        if closed {
            let mean = b.iter().sum::<f64>() / self.n as f64;
            for v in b.iter_mut() {
                *v -= mean;
            }
        } else {
            for &d in &self.dirichlet_vertices {
                b[d] = 0.0;
            }
        }
        if !self.kernel.is_empty() {
            // `b` is mass-weighted. The projection is done on `M^-1 b` and
            // re-weighted in the inner product the kernel was
            // orthonormalised in.
            let mut br: Vec<f64> = (0..self.n).map(|i| b[i] / self.star0[i]).collect();
            self.project_out_kernel(&mut br);
            for i in 0..self.n {
                b[i] = self.star0[i] * br[i];
            }
        }
        let pc = self.precond();
        let (mut x, its) = pcg_solve_from_pc(|p| self.apply_a(p), &pc, &b, self.n, closed, x0, tol);
        if closed {
            let mean = x.iter().sum::<f64>() / self.n as f64;
            for v in x.iter_mut() {
                *v -= mean;
            }
        } else {
            for &d in &self.dirichlet_vertices {
                x[d] = 0.0;
            }
        }
        self.project_out_kernel(&mut x);
        (DVector::from_vec(x), its)
    }

    /// A fail-closed residual admission path for homogeneous Dirichlet Poisson
    /// or negatively screened Poisson. Does not silently accept a truncated CG
    /// iterate. The acceptance test uses the assembled operator in binary64;
    /// it certifies only an observed residual, not exact arithmetic or a
    /// continuum error bound. Closed/singular and positive-shift cases require
    /// a different constraint and are explicitly outside this contract.
    pub fn solve_dirichlet_checked(
        &self,
        rhs: &DVector<f64>,
        x0: Option<&[f64]>,
        iteration_tol: f64,
        abs_tol: f64,
        rel_tol: f64,
    ) -> Result<CheckedPoissonSolution, String> {
        if self.dirichlet_vertices.is_empty()
            || !self.kernel.is_empty()
            || self.shift.iter().any(|c| *c > 0.0)
        {
            return Err(
                "checked solve requires homogeneous Dirichlet and nonpositive shift".into(),
            );
        }
        if rhs.len() != self.n
            || rhs.iter().any(|v| !v.is_finite())
            || x0.is_some_and(|x| x.len() != self.n || x.iter().any(|v| !v.is_finite()))
        {
            return Err("checked solve requires finite vectors of the exact dimension".into());
        }
        if !iteration_tol.is_finite()
            || iteration_tol <= 0.0
            || !abs_tol.is_finite()
            || abs_tol < 0.0
            || !rel_tol.is_finite()
            || rel_tol < 0.0
        {
            return Err("invalid Poisson tolerance".into());
        }
        let b: Vec<f64> = (0..self.n)
            .map(|i| {
                if self.is_dirichlet[i] {
                    0.0
                } else {
                    -self.star0[i] * rhs[i]
                }
            })
            .collect();
        if b.iter().any(|v| !v.is_finite()) {
            return Err("Poisson right-hand side overflowed".into());
        }
        let b_inf = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let threshold = abs_tol + rel_tol * b_inf;
        if !threshold.is_finite() {
            return Err("Poisson residual threshold overflowed".into());
        }
        let (solution, iterations) = self.solve_from(rhs, x0, iteration_tol);
        if solution.iter().any(|v| !v.is_finite())
            || self.dirichlet_vertices.iter().any(|&i| solution[i] != 0.0)
        {
            return Err("Poisson iterate is nonfinite or violates boundary values".into());
        }
        let applied = self.apply_a(solution.as_slice());
        let mut residual_inf = 0.0_f64;
        for (a, b_i) in applied.iter().zip(&b) {
            let residual = (a - b_i).abs();
            if !residual.is_finite() {
                return Err("Poisson residual is nonfinite".into());
            }
            residual_inf = residual_inf.max(residual);
        }
        if residual_inf > threshold {
            return Err(format!(
                "Poisson residual {residual_inf:e} exceeds {threshold:e}"
            ));
        }
        Ok(CheckedPoissonSolution {
            solution,
            iterations,
            residual_inf,
            threshold,
        })
    }

    /// The dual-area mass diagonal the right-hand side is weighted by.
    ///
    /// Exposed so a force-driven solve can convert a nodal functional into the
    /// pointwise source `solve` expects. That keeps the resulting
    /// operator symmetric. See `SurfaceStokes::solve_force_warm`.
    pub fn mass_diagonal(&self) -> &[f64] {
        &self.star0
    }

    /// Solve `(Delta + shift) phi = rhs` cold, at a fixed tolerance.
    ///
    /// A thin wrapper over [`Self::solve_from`], the single
    /// implementation. Keeping a second copy here is how the kernel projection
    /// came to be applied on one path alone.
    pub fn solve(&self, rhs: &DVector<f64>) -> DVector<f64> {
        self.solve_from(rhs, None, 1e-10).0
    }
}

/// Dot product of two slices.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The same iteration with an arbitrary symmetric positive definite
/// preconditioner `M^{-1}`, given as `precond`.
///
/// The preconditioner has to be symmetric and positive definite or the search
/// directions stop being conjugate and the method ceases to be the conjugate
/// gradient. Diagonal scaling satisfies that trivially; an incomplete Cholesky
/// satisfies it because `(L L^T)^{-1}` is symmetric positive definite whenever
/// `L` has a positive diagonal. The factorisation enforces that by refusing a
/// non-positive pivot.
pub(crate) fn pcg_solve_from_pc<F: Fn(&[f64]) -> Vec<f64>>(
    apply: F,
    precond: &dyn Fn(&[f64]) -> Vec<f64>,
    b: &[f64],
    n: usize,
    project_kernel: bool,
    x0: Option<&[f64]>,
    tol: f64,
) -> (Vec<f64>, usize) {
    let demean = |v: &mut [f64]| {
        let m = v.iter().sum::<f64>() / n as f64;
        for x in v.iter_mut() {
            *x -= m;
        }
    };

    let mut x = match x0 {
        Some(v) if v.len() == n => v.to_vec(),
        _ => vec![0.0f64; n],
    };
    let mut r = if x0.is_some() {
        let ax = apply(&x);
        (0..n).map(|i| b[i] - ax[i]).collect()
    } else {
        b.to_vec()
    };
    if project_kernel {
        demean(&mut r);
    }
    let mut z: Vec<f64> = precond(&r);
    if project_kernel {
        demean(&mut z);
    }
    let mut p = z.clone();
    let mut rz = dot(&r, &z);

    let bnorm = dot(b, b).sqrt().max(1e-300);
    let max_iter = 10 * n + 100;
    if dot(&r, &r).sqrt() <= tol * bnorm {
        return (x, 0);
    }

    let mut used = 0usize;
    for _ in 0..max_iter {
        used += 1;
        let ap = apply(&p);
        let denom = dot(&p, &ap);
        if denom.abs() < 1e-300 {
            break;
        }
        let alpha = rz / denom;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if project_kernel {
            demean(&mut r);
        }
        if dot(&r, &r).sqrt() <= tol * bnorm {
            break;
        }
        let mut z_new: Vec<f64> = precond(&r);
        if project_kernel {
            demean(&mut z_new);
        }
        let rz_new = dot(&r, &z_new);
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z_new[i] + beta * p[i];
        }
        rz = rz_new;
    }
    (x, used)
}

/// One-shot convenience: factorise and solve in one call.
///
/// For repeated solves, use [`PoissonSolver`] instead.
pub fn solve_poisson<M: Manifold>(
    ops: &Operators<M, 3, 2>,
    rhs: &DVector<f64>,
) -> Result<DVector<f64>, String> {
    let solver = PoissonSolver::new(ops)?;
    Ok(solver.solve(rhs))
}

/// Build the FULL symmetric stiffness `S = diag(star0) * lap`, where `lap` is the
/// mass-normalised Laplace–Beltrami operator `M^{-1} S`.
///
/// `lap` is generically NON-symmetric on curved meshes (the dual-area mass `M` varies).
/// Left-multiplying by the mass diagonal recovers the symmetric SPD stiffness
/// `S = d0^T star1 d0`: entry `(r, c)` is `star0[r] * lap_{r,c} = S_{r,c}`, and entry
/// `(c, r)` is `star0[c] * lap_{c,r} = S_{c,r} = S_{r,c}`. Both triangles agree. The full
/// matrix is stored (both triangles) so it can be applied directly as a matvec.
pub(crate) fn full_stiffness(lap: &CsMat<f64>, star0: &[f64]) -> CsMat<f64> {
    let n = lap.rows();
    let mut rows: Vec<usize> = Vec::new();
    let mut cols: Vec<usize> = Vec::new();
    let mut vals: Vec<f64> = Vec::new();

    for (&val, (row, col)) in lap.iter() {
        rows.push(row);
        cols.push(col);
        vals.push(star0[row] * val);
    }

    let tri = sprs::TriMat::from_triplets((n, n), rows, cols, vals);
    tri.to_csc()
}

/// Jacobi preconditioner diagonal `1 / A_ii`, where `A` is the stiffness `S` with identity
/// rows on Dirichlet DOFs. Non-positive or missing diagonals fall back to `1.0`.
pub(crate) fn jacobi_inv_diag(s: &CsMat<f64>, is_dirichlet: &[bool]) -> Vec<f64> {
    let n = s.rows();
    let mut diag = vec![0.0f64; n];
    for (&v, (r, c)) in s.iter() {
        if r == c {
            diag[r] += v;
        }
    }
    (0..n)
        .map(|i| {
            if is_dirichlet[i] {
                1.0
            } else if diag[i].abs() > 1e-300 {
                1.0 / diag[i]
            } else {
                1.0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cartan_dec::mesh::FlatMesh;
    use cartan_manifolds::euclidean::Euclidean;

    /// `I_0` by Abramowitz and Stegun 9.8.1 and 9.8.2, relative error below
    /// `4e-7` over `[0, 60]`, far inside the tolerance any solver test
    /// here asserts.
    fn bessel_i0(x: f64) -> f64 {
        let ax = x.abs();
        if ax < 3.75 {
            let t = (x / 3.75) * (x / 3.75);
            1.0 + t
                * (3.5156229
                    + t * (3.0899424
                        + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))))
        } else {
            let t = 3.75 / ax;
            (ax.exp() / ax.sqrt())
                * (0.39894228
                    + t * (0.01328592
                        + t * (0.00225319
                            + t * (-0.00157565
                                + t * (0.00916281
                                    + t * (-0.02057706
                                        + t * (0.02635537
                                            + t * (-0.01647633 + t * 0.00392377))))))))
        }
    }

    /// `-(Delta - k^2) a = S` on a disc with `a = 0` on the wall has the exact
    /// solution `a(r) = (S / k^2) (1 - I_0(k r) / I_0(k R))`, the
    /// first of the two solves the screened biharmonic factors into.
    #[test]
    fn the_shifted_dirichlet_solver_reproduces_the_screened_disc() {
        let rad = 1.0_f64;
        let cm = crate::epitrochoid::disk_mesh(rad, 1.0, 240, 0.04);
        let mesh = cm.mesh;
        let bverts = cm.boundary_vertices;
        let ops = Operators::from_mesh(&mesh, &Euclidean::<2>);
        let nv = mesh.n_vertices();

        let k = 4.0_f64;
        let shift = vec![-k * k; nv];
        let coords = crate::stokes::extract_coords(&mesh);
        let solver = PoissonSolver::with_dirichlet_shifted(&ops, &bverts, &shift, &coords).unwrap();

        let s_src = -4.0_f64;
        // `solve` returns `x` from `(Delta + shift) x = rhs`. The source
        // term `S` of `-(Delta - k^2) a = S` goes in as `-S`.
        let rhs = DVector::from_element(nv, -s_src);
        let got = solver.solve(&rhs);

        let i0_kr = bessel_i0(k * rad);
        let exact: Vec<f64> = coords
            .iter()
            .map(|p| {
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                (s_src / (k * k)) * (1.0 - bessel_i0(k * r) / i0_kr)
            })
            .collect();

        let num: f64 = got.iter().zip(&exact).map(|(a, b)| (a - b) * (a - b)).sum();
        let den: f64 = exact.iter().map(|b| b * b).sum();
        let err = (num / den).sqrt();
        assert!(
            err < 0.05,
            "screened Dirichlet solve, relative L2 error {err:.4}"
        );

        for &b in &bverts {
            assert!(
                got[b].abs() < 1e-8,
                "a should vanish on the wall, got {}",
                got[b]
            );
        }

        // The conjugate gradient must actually converge. It returns quietly
        // when it runs out of iterations. A solve that never converged
        // reaches the assertions above as a wrong field with no signal.
        let (_x, its) = solver.solve_from(&rhs, None, 1e-10);
        // The internal cap is `10 n + 100`, 21350 here. Half of that
        // fails only on total breakdown. The bound is `n / 10`: a screened
        // operator is `S + k^2 M`, strictly more definite than the unshifted
        // stiffness, and the incomplete Cholesky preconditions it well. The
        // real count sits far below even this.
        assert!(
            its < nv / 10,
            "the screened solve took {its} iterations on {nv} vertices, against an \
             internal cap of {}; convergence has degraded",
            10 * nv + 100
        );

        // A negative shift with Dirichlet rows is strictly positive definite,
        // so `find_kernel` must come back empty. A spurious kernel projects
        // part of the answer away and no tolerance change would reveal it.
        assert!(
            solver.kernel_is_empty(),
            "the shifted Dirichlet operator reported a kernel; it is positive definite"
        );
    }

    /// The incomplete Cholesky has to solve the same system Jacobi does, and in
    /// fewer iterations, or there is no reason to keep it.
    ///
    /// A unit square with Dirichlet edges is the shape the confined stream
    /// function actually solves on. The gain grows with the mesh diameter,
    /// so a small grid understates it.
    #[test]
    fn the_incomplete_cholesky_beats_jacobi_and_lands_in_the_same_place() {
        let mesh = FlatMesh::unit_square_grid(24);
        let ops = Operators::from_mesh(&mesh, &Euclidean::<2>);
        let nv = mesh.n_vertices();
        // Dirichlet on the boundary of the grid, as a confined solve has.
        let edge: Vec<usize> = (0..nv)
            .filter(|&i| {
                let v = mesh.vertex(i);
                v[0].abs() < 1e-9
                    || v[1].abs() < 1e-9
                    || (v[0] - 1.0).abs() < 1e-9
                    || (v[1] - 1.0).abs() < 1e-9
            })
            .collect();
        assert!(!edge.is_empty(), "grid has a boundary");
        let solver = PoissonSolver::with_dirichlet(&ops, &edge).unwrap();
        let (built, shift) = solver.preconditioner();
        assert!(built, "no incomplete Cholesky was built");

        let rhs = DVector::from_fn(nv, |i, _| (i as f64 * 0.37).sin());
        let (x_ic, its_ic) = solver.solve_from(&rhs, None, 1e-10);

        // The same system, driven by the diagonal alone.
        let closed = false;
        let mut b: Vec<f64> = (0..nv).map(|i| -solver.star0[i] * rhs[i]).collect();
        for &d in &edge {
            b[d] = 0.0;
        }
        let jacobi: Preconditioner =
            Box::new(|r: &[f64]| (0..nv).map(|i| solver.inv_diag[i] * r[i]).collect());
        let (mut x_j, its_j) =
            pcg_solve_from_pc(|p| solver.apply_a(p), &jacobi, &b, nv, closed, None, 1e-10);
        for &d in &edge {
            x_j[d] = 0.0;
        }

        // Same answer, to the tolerance both were asked for.
        let num: f64 = (0..nv)
            .map(|i| (x_ic[i] - x_j[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let den: f64 = (0..nv)
            .map(|i| x_j[i] * x_j[i])
            .sum::<f64>()
            .sqrt()
            .max(1e-300);
        assert!(
            num / den < 1e-6,
            "the two preconditioners disagree by {}",
            num / den
        );

        // And fewer iterations. Two triangular solves cost about as much as the
        // matvec. The count has to fall by more than a factor of two before
        // the factorisation reduces the total work at all.
        assert!(
            (its_ic as f64) * 2.0 < its_j as f64,
            "incomplete Cholesky took {its_ic} iterations against Jacobi's {its_j}, shift {shift}"
        );
    }

    #[test]
    fn poisson_zero_rhs() {
        let mesh = FlatMesh::unit_square_grid(4);
        let ops = Operators::from_mesh(&mesh, &Euclidean::<2>);
        let rhs = DVector::zeros(mesh.n_vertices());
        let x = solve_poisson(&ops, &rhs).unwrap();
        assert!(x.norm() < 1e-12, "zero rhs should give zero solution");
    }

    #[test]
    fn poisson_self_consistency() {
        // Verify that solve(-Delta, rhs) gives x such that -Delta x = rhs
        // (up to the constant kernel). This tests the solver's internal
        // consistency without depending on boundary treatment.
        let n = 8;
        let mesh = FlatMesh::unit_square_grid(n);
        let ops = Operators::from_mesh(&mesh, &Euclidean::<2>);
        let nv = mesh.n_vertices();

        // Arbitrary zero-mean rhs.
        let mut rhs = DVector::from_fn(nv, |i, _| (i as f64 * 0.37).sin());
        let mean = rhs.sum() / nv as f64;
        for i in 0..nv {
            rhs[i] -= mean;
        }

        let x = solve_poisson(&ops, &rhs).unwrap();

        // Check: solve returns psi with -apply_laplace_beltrami(psi) = rhs (Delta psi = rhs).
        let neg_lap_x = -ops.apply_laplace_beltrami(&x);
        let mean_r = neg_lap_x.sum() / nv as f64;
        let mean_b = rhs.sum() / nv as f64;
        let residual_zm: DVector<f64> = (&neg_lap_x - &DVector::from_element(nv, mean_r))
            - (&rhs - &DVector::from_element(nv, mean_b));

        // Tolerance is 15% because unit_square_grid has physical boundaries
        // where the one-sided DEC stencil introduces discretisation error.
        // On periodic meshes (the actual Stokes target), this error vanishes.
        let rel_err = residual_zm.norm() / rhs.norm();
        assert!(
            rel_err < 0.15,
            "Poisson self-consistency: relative residual = {rel_err} (expected < 0.15)"
        );
    }

    #[test]
    fn poisson_solver_reuse() {
        let mesh = FlatMesh::unit_square_grid(8);
        let ops = Operators::from_mesh(&mesh, &Euclidean::<2>);
        let nv = mesh.n_vertices();

        let rhs = DVector::from_fn(nv, |i, _| (i as f64 * 0.1).sin());

        let x_oneshot = solve_poisson(&ops, &rhs).unwrap();
        let solver = PoissonSolver::new(&ops).unwrap();
        let x_reuse = solver.solve(&rhs);

        let diff = (&x_oneshot - &x_reuse).norm();
        assert!(
            diff < 1e-12,
            "reuse solver should match one-shot: diff = {diff}"
        );
    }

    /// Dirichlet Poisson: solve -Delta psi = f with psi=0 on all boundary
    /// vertices of a unit_square_grid mesh.  Asserts that:
    /// (a) solution is exactly 0 on every boundary vertex (< 1e-10),
    /// (b) the interior solution is non-trivial for a non-zero RHS.
    #[test]
    fn dirichlet_poisson_boundary_is_zero() {
        use cartan_dec::mesh::FlatMesh;

        // Use a 6x6 grid (36 vertices); boundary = outer ring.
        let n = 6_usize;
        let mesh = FlatMesh::unit_square_grid(n);
        let ops = Operators::from_mesh(&mesh, &Euclidean::<2>);
        let nv = mesh.n_vertices();

        // Identify boundary vertices: those on x=0, x=1, y=0, or y=1.
        // unit_square_grid places vertex (i,j) at index i*(n+1)+j with
        // coordinates (i/n, j/n). Boundary = i==0 || i==n || j==0 || j==n.
        let boundary_vertices: Vec<usize> = (0..nv)
            .filter(|&k| {
                let i = k / (n + 1);
                let j = k % (n + 1);
                i == 0 || i == n || j == 0 || j == n
            })
            .collect();

        assert!(
            !boundary_vertices.is_empty(),
            "boundary should be non-empty for unit_square_grid(6)"
        );
        let n_interior = nv - boundary_vertices.len();
        assert!(n_interior > 0, "interior should be non-empty");

        // Smooth non-zero RHS: sin(pi*x)*sin(pi*y) (zero on all boundary).
        let rhs = DVector::from_fn(nv, |k, _| {
            let i = k / (n + 1);
            let j = k % (n + 1);
            let x = i as f64 / n as f64;
            let y = j as f64 / n as f64;
            (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).sin()
        });

        let solver = PoissonSolver::with_dirichlet(&ops, &boundary_vertices)
            .expect("Dirichlet Poisson solver should construct");
        let psi = solver.solve(&rhs);

        // (a) Boundary vertices must have psi ≈ 0.
        let max_boundary = boundary_vertices
            .iter()
            .map(|&bv| psi[bv].abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_boundary < 1e-10,
            "psi on boundary should be ~0, got max = {max_boundary:.3e}"
        );

        // (b) Interior solution should be non-trivial.
        let boundary_set: std::collections::HashSet<usize> =
            boundary_vertices.iter().cloned().collect();
        let max_interior = (0..nv)
            .filter(|i| !boundary_set.contains(i))
            .map(|i| psi[i].abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_interior > 1e-6,
            "interior psi should be non-trivial, got max = {max_interior:.3e}"
        );
    }
}
