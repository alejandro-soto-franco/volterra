use cartan_dec::{FlatMesh, Operators};
use cartan_manifolds::euclidean::Euclidean;
use nalgebra::DVector;
use volterra_dec::poisson::PoissonSolver;

fn fixture(n: usize) -> (FlatMesh, Operators<Euclidean<2>, 3, 2>, Vec<usize>) {
    let mesh = FlatMesh::unit_square_grid(n);
    let ops = Operators::from_mesh(&mesh, &Euclidean::<2>);
    let boundary = (0..mesh.n_vertices())
        .filter(|&i| {
            let p = mesh.vertex(i);
            p[0] == 0.0 || p[0] == 1.0 || p[1] == 0.0 || p[1] == 1.0
        })
        .collect();
    (mesh, ops, boundary)
}

#[test]
fn checked_manufactured_poisson_and_screened_poisson() {
    for n in [2, 4, 8, 16] {
        let (mesh, ops, boundary) = fixture(n);
        let u = DVector::from_iterator(
            mesh.n_vertices(),
            (0..mesh.n_vertices()).map(|i| {
                let p = mesh.vertex(i);
                p[0] * (1.0 - p[0]) * p[1] * (1.0 - p[1])
            }),
        );
        let coords: Vec<[f64; 3]> = (0..mesh.n_vertices())
            .map(|i| {
                let p = mesh.vertex(i);
                [p[0], p[1], 0.0]
            })
            .collect();
        for shift in [0.0, -1.0, -16.0] {
            let rhs = -ops.apply_laplace_beltrami(&u) + shift * &u;
            let solver = if shift == 0.0 {
                PoissonSolver::with_dirichlet(&ops, &boundary).unwrap()
            } else {
                PoissonSolver::with_dirichlet_shifted(
                    &ops,
                    &boundary,
                    &vec![shift; mesh.n_vertices()],
                    &coords,
                )
                .unwrap()
            };
            let out = solver
                .solve_dirichlet_checked(&rhs, None, 1e-12, 1e-12, 1e-10)
                .unwrap();
            assert!(out.residual_inf <= out.threshold);
            assert!((&out.solution - &u).amax() < 2e-10, "n={n}, shift={shift}");
            assert!(boundary.iter().all(|&i| out.solution[i] == 0.0));
        }
    }
}

#[test]
fn malformed_inputs_fail_closed() {
    let (mesh, mut ops, boundary) = fixture(4);
    let n = mesh.n_vertices();
    assert!(PoissonSolver::with_dirichlet(&ops, &[n]).is_err());
    assert!(
        PoissonSolver::with_dirichlet_shifted(&ops, &boundary, &vec![f64::NAN; n], &[]).is_err()
    );
    assert!(PoissonSolver::with_dirichlet_shifted(&ops, &boundary, &vec![-1.0; n], &[]).is_err());
    let solver = PoissonSolver::with_dirichlet(&ops, &boundary).unwrap();
    let rhs = DVector::from_element(n, 1.0);
    let short = DVector::zeros(n - 1);
    let bad = DVector::from_element(n, f64::NAN);
    assert!(
        solver
            .solve_dirichlet_checked(&short, None, 1e-10, 1e-9, 0.0)
            .is_err()
    );
    assert!(
        solver
            .solve_dirichlet_checked(&bad, None, 1e-10, 1e-9, 0.0)
            .is_err()
    );
    assert!(
        solver
            .solve_dirichlet_checked(&rhs, Some(&[0.0]), 1e-10, 1e-9, 0.0)
            .is_err()
    );
    assert!(
        solver
            .solve_dirichlet_checked(&rhs, None, f64::NAN, 1e-9, 0.0)
            .is_err()
    );
    assert!(
        solver
            .solve_dirichlet_checked(&rhs, None, 1e-10, -1.0, 0.0)
            .is_err()
    );
    assert!(
        solver
            .solve_dirichlet_checked(&rhs, None, 1e-10, 0.0, f64::INFINITY)
            .is_err()
    );
    // The iterations can stop immediately at a deliberately huge iteration tolerance,
    // but the separate residual gate must refuse the inaccurate iterate.
    assert!(
        solver
            .solve_dirichlet_checked(&rhs, None, 1e9, 0.0, 0.0)
            .is_err()
    );
    let closed = PoissonSolver::new(&ops).unwrap();
    assert!(
        closed
            .solve_dirichlet_checked(&rhs, None, 1e-10, 1e-9, 0.0)
            .is_err()
    );
    ops.hodge.star[0][0] = 0.0;
    assert!(PoissonSolver::new(&ops).is_err());
}
