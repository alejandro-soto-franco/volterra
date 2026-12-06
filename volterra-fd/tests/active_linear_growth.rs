//! The wet 3D runner against the linear theory of its own discretised equations.
//!
//! A uniform director along `x` with a small bend perturbation `Q_xy ~ cos(k x)`
//! grows or decays at a rate fixed by the linearised equations. For the
//! runner's scheme (central differences, the spectral Stokes solve with the
//! wavenumber `sin(k dx)/dx`, the 7-point Laplacian and forward Euler) the bend
//! mode decouples and its one-step growth factor is
//!
//! ```text
//! 1 + dt [ zeta q (1 + xi/3) / (2 eta) - Gamma kappa (2 - 2 cos(k dx)) / dx^2 ]
//! ```
//!
//! The active drive does not depend on `k`: the force carries one factor of
//! the difference wavenumber and the Stokes solve divides by its square, and
//! the velocity gradient restores the factor. The `xi/3` is the alignment
//! term of volterra's corotation for this geometry. bench/active compares the
//! same rates for many modes with Ludwig and Dedalus.

use volterra_core::{ActiveNematicParams3D, QField3D};
use volterra_fd::runner_3d::run_wet_active_nematic_3d;

fn params(nx: usize, zeta: f64, xi: f64) -> ActiveNematicParams3D {
    let mut p = ActiveNematicParams3D::default_test();
    let (a0, gamma) = (0.02, 3.0);
    p.nx = nx;
    p.ny = 4;
    p.nz = 4;
    p.dx = 1.0;
    p.dt = 1.0;
    p.k_r = 0.04;
    p.gamma_r = 0.3375;
    p.eta = 1.3333;
    p.zeta_eff = zeta;
    p.lambda = xi;
    p.noise_amp = 0.0;
    // Ludwig's bulk constants with volterra's activity shift undone.
    p.a_landau = a0 * (1.0 - gamma / 3.0) + zeta / 2.0;
    p.b_landau = -a0 * gamma / 3.0;
    p.c_landau = a0 * gamma / 2.0;
    p
}

fn bend_amplitude(q: &QField3D, m: usize) -> f64 {
    let nx = q.nx;
    let (mut re, mut im) = (0.0, 0.0);
    for i in 0..nx {
        let th = 2.0 * std::f64::consts::PI * (m * i) as f64 / nx as f64;
        let mut s = 0.0;
        for j in 0..q.ny {
            for l in 0..q.nz {
                s += q.q[q.idx(i, j, l)][1];
            }
        }
        re += s * th.cos();
        im += s * th.sin();
    }
    (re * re + im * im).sqrt()
}

fn measured_and_predicted(zeta: f64, xi: f64, m: usize) -> (f64, f64) {
    let nx = 64;
    let steps = 400;
    let p = params(nx, zeta, xi);
    // Ludwig's uniaxial equilibrium at gamma = 3. `equilibrium_q` reads
    // `a_landau` without the activity shift and would miss it.
    let qeq = 0.5;
    let mut q0 = QField3D::zeros(nx, 4, 4, 1.0);
    for i in 0..nx {
        let th = 2.0 * std::f64::consts::PI * (m * i) as f64 / nx as f64;
        for j in 0..4 {
            for l in 0..4 {
                let k = q0.idx(i, j, l);
                q0.q[k] = [2.0 * qeq / 3.0, 1e-7 * th.cos(), 0.0, -qeq / 3.0, 0.0];
            }
        }
    }
    let dir = std::env::temp_dir().join(format!("volterra_active_linear_{m}_{xi}"));
    std::fs::create_dir_all(&dir).unwrap();
    let (q, _, _) = run_wet_active_nematic_3d(&q0, &p, steps, 0, &dir, false);
    let measured = (bend_amplitude(&q, m) / bend_amplitude(&q0, m)).ln() / steps as f64;
    let k = 2.0 * std::f64::consts::PI * m as f64 / nx as f64;
    let rate =
        zeta * qeq * (1.0 + xi / 3.0) / (2.0 * p.eta) - p.gamma_r * p.k_r * (2.0 - 2.0 * k.cos());
    (measured, (1.0 + rate).ln())
}

#[test]
fn bend_modes_grow_at_the_rate_of_the_discrete_linear_theory() {
    for &(xi, m) in &[(0.0, 2), (0.7, 2), (0.7, 6), (0.7, 12)] {
        let (got, want) = measured_and_predicted(0.0025, xi, m);
        assert!(
            (got - want).abs() < 1e-6 * want.abs().max(1e-4),
            "xi={xi} m={m}: measured {got:.9e}, theory {want:.9e}"
        );
    }
}

#[test]
fn passive_bend_modes_decay_by_rotational_diffusion_alone() {
    // No activity, no flow: the wet runner's director relaxes at Gamma kappa k^2
    // on the 7-point stencil, without the backflow Beris–Edwards would add.
    let (got, want) = measured_and_predicted(0.0, 0.7, 4);
    assert!(
        (got - want).abs() < 1e-6 * want.abs(),
        "measured {got:.9e}, theory {want:.9e}"
    );
}
