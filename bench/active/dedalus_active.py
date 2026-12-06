"""Dedalus reference solver for the 3D active nematic comparison.

Solves, on a triply periodic box with a Fourier basis in every direction,
either of two models:

``volterra``
    The equations of volterra's ``run_wet_active_nematic_3d``:

        dQ/dt = -u.grad Q + S_v(W, Q) + Gamma H
        S_v   = xi (D Q + Q D) - 2 xi Q tr(Q D) + Omega Q - Q Omega
        H     = kappa lap Q - a Q - 2c tr(Q^2) Q - 3b (Q^2 - tr(Q^2) I / 3)
        eta lap u - grad p = zeta div Q,   div u = 0

    with ``a`` the effective coefficient (volterra's ``a_landau - zeta/2``).

``be``
    Beris–Edwards as Ludwig solves it, in the Stokes limit: the corotation
    term with the ``(Q + I/3)`` factors and the passive stress

        Pi = 2 xi (Q + I/3) tr(Q H) - xi H (Q + I/3) - xi (Q + I/3) H
             + Q H - H Q

    plus the Ericksen and isotropic parts, whose divergence is
    ``-(d_a Q_cd) H_cd``. The flow obeys ``eta lap u - grad p = -div(Pi - zeta Q)``.

Usage (under a Python with Dedalus 3):

    dedalus_active.py PARAMS.json IC.npy MODEL T DT SNAP_EVERY_T OUT_DIR [DEALIAS]

PARAMS.json gives ``dx, kappa, Gamma, eta, zeta, xi, a, b, c``. The grid is
that of IC.npy, shape (nx, ny, nz, 5) in volterra's component order
``[q11, q12, q13, q22, q23]``, sampled at ``x_i = i dx``. Snapshots go to
OUT_DIR as ``q_<t>.npy`` and ``u_<t>.npy``. The last line printed is
``WALL_S <s> STEPS <n> SITES <n>``.

House style: British English, no em dashes.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

import dedalus.public as d3


def main() -> None:
    if len(sys.argv) not in (8, 9):
        sys.exit(__doc__)
    par = json.loads(Path(sys.argv[1]).read_text())
    ic = np.load(sys.argv[2])
    model = sys.argv[3]
    t_end = float(sys.argv[4])
    dt = float(sys.argv[5])
    snap_every = float(sys.argv[6])
    out = Path(sys.argv[7])
    dealias = float(sys.argv[8]) if len(sys.argv) == 9 else 1.5
    out.mkdir(parents=True, exist_ok=True)
    assert model in ("volterra", "be")

    nx, ny, nz, _ = ic.shape
    dx = par["dx"]
    kap, gam, eta, zeta, xi = par["kappa"], par["Gamma"], par["eta"], par["zeta"], par["xi"]
    a, b, c = par["a"], par["b"], par["c"]

    coords = d3.CartesianCoordinates("x", "y", "z")
    dist = d3.Distributor(coords, dtype=np.float64)
    bases = [
        d3.RealFourier(coords[name], size=n, bounds=(0, n * dx), dealias=dealias)
        for name, n in zip("xyz", (nx, ny, nz))
    ]
    names = ["q11", "q12", "q13", "q22", "q23"]
    qf = [dist.Field(name=n, bases=bases) for n in names]
    uf = [dist.Field(name=f"u{i}", bases=bases) for i in "xyz"]
    p = dist.Field(name="p", bases=bases)
    tau_p = dist.Field(name="tau_p")
    tau_u = [dist.Field(name=f"tau_u{i}") for i in "xyz"]

    for k, f in enumerate(qf):
        f["g"] = ic[..., k]

    def d(i, f):
        return d3.Differentiate(f, coords[i])

    q11, q12, q13, q22, q23 = qf
    q33 = -(q11 + q22)
    Q = [[q11, q12, q13], [q12, q22, q23], [q13, q23, q33]]
    u = uf
    eye = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]

    def mm(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    def tr(A):
        return A[0][0] + A[1][1] + A[2][2]

    def add(*Ms):
        return [[sum(M[i][j] for M in Ms) for j in range(3)] for i in range(3)]

    def scale(s, A):
        return [[s * A[i][j] for j in range(3)] for i in range(3)]

    QQ = mm(Q, Q)
    trQ2 = tr(QQ)
    # Bulk molecular field, traceless projection of the cubic term.
    hb = [[-a * Q[i][j] - 2.0 * c * trQ2 * Q[i][j] - 3.0 * b * (QQ[i][j] - eye[i][j] * trQ2 / 3.0)
           for j in range(3)] for i in range(3)]
    # G[i][j] = d_i u_j. D symmetric part. Om[i][j] = (d_j u_i - d_i u_j)/2.
    G = [[d(i, u[j]) for j in range(3)] for i in range(3)]
    D = [[0.5 * (G[i][j] + G[j][i]) for j in range(3)] for i in range(3)]
    Om = [[0.5 * (G[j][i] - G[i][j]) for j in range(3)] for i in range(3)]
    Qp = [[Q[i][j] + eye[i][j] / 3.0 for j in range(3)] for i in range(3)]

    if model == "volterra":
        trQD = tr(mm(Q, D))
        S = add(scale(xi, add(mm(D, Q), mm(Q, D))), scale(-2.0 * xi * trQD, Q),
                mm(Om, Q), scale(-1.0, mm(Q, Om)))
    else:
        trQW = tr(mm(Q, D))
        A1 = [[xi * D[i][j] + Om[i][j] for j in range(3)] for i in range(3)]
        A2 = [[xi * D[i][j] - Om[i][j] for j in range(3)] for i in range(3)]
        S = add(mm(A1, Qp), mm(Qp, A2), scale(-2.0 * xi * trQW, Qp))

    comps = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)]
    # Active force zeta * div(Q) enters as eta lap u - grad p = zeta div Q, i.e.
    # -eta lap u + grad p = -zeta d_b Q_ab.
    force = [-zeta * sum(d(["x", "y", "z"][bb], Q[aa][bb]) for bb in range(3)) for aa in range(3)]
    if model == "be":
        lapQ = [[d3.lap(Q[i][j]) if not (i == 2 and j == 2) else -(d3.lap(q11) + d3.lap(q22))
                 for j in range(3)] for i in range(3)]
        H = [[kap * lapQ[i][j] + hb[i][j] for j in range(3)] for i in range(3)]
        QH, HQ = mm(Q, H), mm(H, Q)
        trQH = tr(QH)
        HQp, QpH = mm(H, Qp), mm(Qp, H)
        Pi = [[2.0 * xi * Qp[i][j] * trQH - xi * HQp[i][j] - xi * QpH[i][j] + QH[i][j] - HQ[i][j]
               for j in range(3)] for i in range(3)]
        for aa in range(3):
            xa = ["x", "y", "z"][aa]
            force[aa] = force[aa] + sum(d(["x", "y", "z"][bb], Pi[aa][bb]) for bb in range(3)) \
                - sum(d(xa, Q[i][j]) * H[i][j] for i in range(3) for j in range(3))

    problem = d3.IVP(qf + uf + [p, tau_p] + tau_u, namespace={})
    for k, (i, j) in enumerate(comps):
        adv = -(u[0] * d("x", Q[i][j]) + u[1] * d("y", Q[i][j]) + u[2] * d("z", Q[i][j]))
        problem.add_equation((d3.dt(qf[k]) - gam * kap * d3.lap(qf[k]), adv + S[i][j] + gam * hb[i][j]))
    for aa in range(3):
        xa = ["x", "y", "z"][aa]
        problem.add_equation((-eta * d3.lap(u[aa]) + d(xa, p) + tau_u[aa], force[aa]))
    problem.add_equation((d("x", u[0]) + d("y", u[1]) + d("z", u[2]) + tau_p, 0))
    problem.add_equation((d3.integ(p), 0))
    for aa in range(3):
        problem.add_equation((d3.integ(u[aa]), 0))

    solver = problem.build_solver(d3.RK443)
    solver.stop_sim_time = t_end + 0.5 * dt

    def snap():
        t = solver.sim_time
        tag = f"{t:012.4f}"
        for f in qf + uf:
            f.change_scales(1)
        np.save(out / f"q_{tag}.npy", np.stack([np.copy(f["g"]) for f in qf], axis=-1))
        np.save(out / f"u_{tag}.npy", np.stack([np.copy(f["g"]) for f in uf], axis=-1))

    n_steps = int(round(t_end / dt))
    snap_steps = max(1, int(round(snap_every / dt)))
    t0 = time.perf_counter()
    for n in range(n_steps):
        solver.step(dt)
        if (n + 1) % snap_steps == 0:
            snap()
    wall = time.perf_counter() - t0
    print(f"WALL_S {wall:.6f} STEPS {n_steps} SITES {nx * ny * nz}")


if __name__ == "__main__":
    main()
