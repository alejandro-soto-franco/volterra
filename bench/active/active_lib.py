"""Shared pieces of the active nematic comparison: parameters, the mapping
between codes, initial fields, Ludwig file I/O, linear theory and the
statistics measured on every code's output.

Units are Ludwig's lattice units throughout: grid spacing 1, time step 1,
fluid density 1. The Landau–de Gennes constants are Ludwig's
(`lc_a0`, `lc_gamma`, `lc_kappa0 = lc_kappa1`) and the scalar order parameter
`q` is that of `Q = q (n n - I/3)`, so Ludwig's `lc_q_init_amplitude` is
`2q/3`.

House style: British English, no em dashes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Parameters and the mapping between codes
# ---------------------------------------------------------------------------

BASE = dict(A0=0.02, gamma=3.0, kappa=0.04, Gamma=0.3375, eta=1.3333, rho=1.0)


def q_eq(par: dict) -> float:
    """Equilibrium scalar order of Ludwig's bulk free energy."""
    return 0.25 + 0.75 * math.sqrt(1.0 - 8.0 / (3.0 * par["gamma"]))


def bulk_abc(par: dict) -> tuple[float, float, float]:
    """(a, b, c) of H = -a Q - 2c tr(Q^2) Q - 3b (Q^2 - tr(Q^2) I/3)."""
    A0, g = par["A0"], par["gamma"]
    return A0 * (1.0 - g / 3.0), -A0 * g / 3.0, A0 * g / 2.0


def volterra_params(par: dict, dx: float, dt: float) -> dict:
    """ActiveNematicParams3D overrides. volterra's molecular field uses
    a_landau - zeta/2, so a_landau is raised by zeta/2 to keep the bulk equal."""
    a, b, c = bulk_abc(par)
    return dict(dx=dx, dt=dt, k_r=par["kappa"], gamma_r=par["Gamma"], zeta_eff=par["zeta"],
                eta=par["eta"], a_landau=a + par["zeta"] / 2.0, b_landau=b, c_landau=c,
                **{"lambda": par["xi"]}, noise_amp=0.0)


def dedalus_params(par: dict, dx: float) -> dict:
    a, b, c = bulk_abc(par)
    return dict(dx=dx, kappa=par["kappa"], Gamma=par["Gamma"], eta=par["eta"],
                zeta=par["zeta"], xi=par["xi"], a=a, b=b, c=c)


def ludwig_input(par: dict, shape, steps: int, start: int, io_freq: int,
                 h: float = 1.0, s: float = 1.0, init: str | None = None) -> str:
    """Ludwig input file. A grid of spacing h and a time step s in the units
    of BASE map onto Ludwig's unit lattice as Gamma' = s Gamma, kappa' =
    kappa/h^2, eta' = eta/s, zeta' = zeta, A0' = A0 (energy density kept)."""
    nx, ny, nz = shape
    act = par["zeta"] != 0.0
    lines = [
        f"N_cycles {steps}", f"N_start {start}", f"size {nx}_{ny}_{nz}", "grid 1_1_1",
        f"viscosity {par['eta'] / s:.10g}", "isothermal_fluctuations off",
        "free_energy lc_blue_phase", "fd_gradient_calculation 3d_7pt_fluid",
        f"lc_a0 {par['A0']:.10g}", f"lc_gamma {par['gamma']:.10g}", "lc_q0 0.0",
        f"lc_kappa0 {par['kappa'] / h**2:.10g}", f"lc_kappa1 {par['kappa'] / h**2:.10g}",
        f"lc_xi {par['xi']:.10g}", f"lc_Gamma {par['Gamma'] * s:.10g}",
        f"lc_activity {'yes' if act else 'no'}",
        f"lc_q_init_amplitude {2.0 * q_eq(par) / 3.0:.15g}",
        "lc_q_initialisation nematic", "lc_init_nematic 1.0_0.0_0.0",
        f"freq_statistics {max(io_freq, 1)}", f"q_io_freq {io_freq}", f"vel_io_freq {io_freq}",
        "default_io_format binary", "config_at_end no", "random_seed 8361235",
    ]
    if act:
        lines.append(f"lc_active_zeta1 {par['zeta']:.10g}")
    if init:
        lines = [ln for ln in lines if not ln.startswith(("lc_q_initialisation", "lc_init_nematic"))]
        lines.append(f"lc_q_initialisation {init}")
    return "\n".join(lines) + "\n"


# D3Q19 rest weights in Ludwig's velocity order, read off a u = 0, rho = 1
# distribution dump: index 0 rest, then 1/36 and 1/18 as Ludwig lists them.
D3Q19_W = np.array([1 / 3, 1 / 36, 1 / 36, 1 / 18, 1 / 36, 1 / 36, 1 / 36, 1 / 18, 1 / 36,
                    1 / 18, 1 / 18, 1 / 36, 1 / 18, 1 / 36, 1 / 36, 1 / 36, 1 / 18, 1 / 36, 1 / 36])


def ludwig_write_restart(work: Path, step: int, q5: np.ndarray) -> None:
    """Restart files for Ludwig: Q from q5, fluid at rest with density 1.
    Ludwig's binary layout is C order over (x, y, z, component)."""
    nx, ny, nz, _ = q5.shape
    tag = f"{step:09d}.001-001"
    np.ascontiguousarray(q5, dtype="<f8").tofile(work / f"q-{tag}")
    np.tile(D3Q19_W, nx * ny * nz).astype("<f8").tofile(work / f"dist-{tag}")
    np.ones(nx * ny * nz).astype("<f8").tofile(work / f"rho-{tag}")
    np.zeros(nx * ny * nz * 3).astype("<f8").tofile(work / f"vel-{tag}")


def ludwig_read(work: Path, name: str, step: int, shape, ncomp: int) -> np.ndarray:
    return np.fromfile(work / f"{name}-{step:09d}.001-001", dtype="<f8").reshape(*shape, ncomp)


# ---------------------------------------------------------------------------
# Initial fields
# ---------------------------------------------------------------------------

def q5_from_director(n: np.ndarray, q: float) -> np.ndarray:
    Q = q * (n[..., :, None] * n[..., None, :] - np.eye(3) / 3.0)
    return np.stack([Q[..., 0, 0], Q[..., 0, 1], Q[..., 0, 2], Q[..., 1, 1], Q[..., 1, 2]], -1)


def full_q(q5: np.ndarray) -> np.ndarray:
    q11, q12, q13, q22, q23 = np.moveaxis(q5, -1, 0)
    q33 = -(q11 + q22)
    return np.stack([np.stack([q11, q12, q13], -1), np.stack([q12, q22, q23], -1),
                     np.stack([q13, q23, q33], -1)], -2)


def ic_modes(par: dict, nx: int, ny: int, nz: int, modes, amp: float, seed: int) -> np.ndarray:
    """Uniform director along x plus small cosines in Q_xy along x."""
    rng = np.random.default_rng(seed)
    x = np.arange(nx)[:, None, None] * np.ones((1, ny, nz))
    q5 = q5_from_director(np.broadcast_to([1.0, 0.0, 0.0], (nx, ny, nz, 3)), q_eq(par)).copy()
    for m in modes:
        q5[..., 1] += amp * np.cos(2 * np.pi * m * x / nx + rng.uniform(0, 2 * np.pi))
    return q5


def ic_smooth(par: dict, n: int, L: float) -> np.ndarray:
    """Smooth, defect-free director field on an L^3 box sampled on n^3 points,
    the same continuum field at every resolution."""
    x = np.arange(n) * (L / n)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    k = 2 * np.pi / L
    th = 0.6 * np.sin(k * X + 0.3) + 0.4 * np.cos(k * Y - 0.7) + 0.25 * np.sin(2 * k * Z + 1.1)
    ph = 0.35 * np.sin(k * Z + 0.5) + 0.3 * np.cos(k * X + 2 * k * Y)
    nv = np.stack([np.cos(th) * np.cos(ph), np.sin(th) * np.cos(ph), np.sin(ph)], -1)
    return q5_from_director(nv, q_eq(par))


def ic_random(par: dict, n: int, seed: int, smooth: float = 3.0) -> np.ndarray:
    """Random director field smoothed over `smooth` grid spacings."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, n, n, 3))
    k = 2 * np.pi * np.fft.fftfreq(n)
    K2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
    filt = np.exp(-0.5 * K2 * smooth**2)
    for c in range(3):
        v[..., c] = np.fft.ifftn(np.fft.fftn(v[..., c]) * filt).real
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return q5_from_director(v, q_eq(par))


# ---------------------------------------------------------------------------
# Linear theory
# ---------------------------------------------------------------------------

def _mat(v):
    q11, q12, q13, q22, q23 = v
    return np.array([[q11, q12, q13], [q12, q22, q23], [q13, q23, -(q11 + q22)]], dtype=complex)


def _vec(M):
    return np.array([M[0, 0], M[0, 1], M[0, 2], M[1, 1], M[1, 2]])


def _hbulk(Q, a, b, c):
    QQ = Q @ Q
    t = np.trace(QQ)
    return -a * Q - 2 * c * t * Q - 3 * b * (QQ - np.eye(3) * t / 3)


def linear_rates(par: dict, k: np.ndarray, model: str, inertia: bool = False,
                 dx: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues of the linearised dynamics about a uniform director along x.

    model "volterra": volterra's equations (corotation without the I/3 factors,
    no passive stress). model "be": Beris–Edwards as Ludwig solves it.
    `inertia` adds rho du/dt to the Stokes equation. `dx` replaces the
    derivative symbols by volterra's central-difference ones.
    Returns (eigenvalues, xy weights of the eigenvectors).
    """
    a, b, c = bulk_abc(par)
    xi, zeta, eta, G, kap, rho = (par["xi"], par["zeta"], par["eta"], par["Gamma"],
                                  par["kappa"], par.get("rho", 1.0))
    q = q_eq(par)
    Q0 = q * (np.diag([1.0, 0.0, 0.0]) - np.eye(3) / 3)
    I = np.eye(3)
    k = np.asarray(k, float)
    if dx is None:
        kd, lap, kst2 = k, -k @ k, k @ k
    else:
        kd = np.sin(k * dx) / dx
        lap = -np.sum(2 - 2 * np.cos(k * dx)) / dx**2
        kst2 = kd @ kd
    k2 = k @ k if dx is None else kst2
    P = I - np.outer(kd, kd) / (kd @ kd)
    eps = 1e-6
    J = []
    for m in range(5):
        e = np.zeros(5)
        e[m] = eps
        J.append((_vec(_hbulk(Q0 + _mat(e).real, a, b, c)) - _vec(_hbulk(Q0 - _mat(e).real, a, b, c))) / (2 * eps))
    J = np.array(J).T  # dH_bulk/dQ, 5x5

    def dH(v):
        return kap * lap * _mat(v) + _mat(J @ v.real) + 1j * _mat(J @ v.imag)

    def force(v):
        dQ, H = _mat(v), dH(v)
        Pi = -zeta * dQ
        if model == "be":
            Qp = Q0 + I / 3
            Pi = Pi + 2 * xi * Qp * np.trace(Q0 @ H) - xi * (H @ Qp + Qp @ H) + Q0 @ H - H @ Q0
        return 1j * Pi @ kd  # f_a = i kd_b Pi_ab

    def corot(uh):
        w = 1j * np.outer(uh, kd)  # w_ab = d_b u_a
        D = 0.5 * (w + w.T)
        Om = 0.5 * (w - w.T)
        if model == "volterra":
            return xi * (D @ Q0 + Q0 @ D) - 2 * xi * Q0 * np.trace(Q0 @ D) + Om @ Q0 - Q0 @ Om
        Qp = Q0 + I / 3
        return (xi * D + Om) @ Qp + Qp @ (xi * D - Om) - 2 * xi * Qp * np.trace(Q0 @ D)

    n = 8 if inertia else 5
    M = np.zeros((n, n), complex)
    for m in range(n):
        x = np.zeros(n, complex)
        x[m] = 1.0
        v = x[:5]
        if inertia:
            uh = x[5:]
            M[:5, m] = _vec(corot(uh) + G * dH(v))
            M[5:, m] = (-eta * k2 * uh + P @ force(v)) / rho
        else:
            uh = P @ force(v) / (eta * kst2 if dx is not None else eta * k2)
            M[:5, m] = _vec(corot(uh) + G * dH(v))
    ev, vecs = np.linalg.eig(M)
    w = np.abs(vecs[1, :]) ** 2 / np.sum(np.abs(vecs) ** 2, axis=0)
    return ev, w


def bend_rate(par, kx, model, inertia=False, dx=None) -> float:
    """Growth rate of the Q_xy mode with wavevector along the director."""
    ev, w = linear_rates(par, np.array([kx, 0.0, 0.0]), model, inertia, dx)
    sel = w > 1e-3
    return float(np.max(ev[sel].real))


def bend_rate_closed(par, kx, model) -> float:
    """Closed form of the same rate in the Stokes limit."""
    q, z, eta, G, kap, xi = q_eq(par), par["zeta"], par["eta"], par["Gamma"], par["kappa"], par["xi"]
    if model == "volterra":
        return z * q * (1 + xi / 3) / (2 * eta) - G * kap * kx**2
    lam = xi * (q + 2) / (3 * q)
    return z * q * (1 + lam) / (2 * eta) - kap * kx**2 * (G + q**2 * (1 + lam) ** 2 / (2 * eta))


def fit_rates(times: np.ndarray, qxy: np.ndarray, modes, t0: float, t1: float):
    """Growth rate of each Fourier mode m of y-z averaged Q_xy(x, t), fitted on
    ln |c_m| over t0 <= t <= t1. qxy has shape (nt, nx)."""
    nx = qxy.shape[1]
    c = np.fft.fft(qxy, axis=1) / nx
    sel = (times >= t0) & (times <= t1)
    out = []
    for m in modes:
        y = np.log(np.abs(c[sel, m]))
        A = np.vstack([times[sel], np.ones(sel.sum())]).T
        slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
        out.append(slope)
    return np.array(out)


# ---------------------------------------------------------------------------
# Statistics of a turbulent field
# ---------------------------------------------------------------------------

def director_and_s(q5: np.ndarray):
    w, v = np.linalg.eigh(full_q(q5))
    return v[..., :, 2], 1.5 * w[..., 2]


def pierced_plaquettes(n: np.ndarray) -> int:
    """Plaquettes around which the director is not orientable: a disclination
    line passes through each one."""
    count = 0
    for ax_a, ax_b in ((0, 1), (1, 2), (0, 2)):
        c0 = n
        c1 = np.roll(n, -1, axis=ax_a)
        c2 = np.roll(c1, -1, axis=ax_b)
        c3 = np.roll(n, -1, axis=ax_b)
        m = c0
        sign = np.ones(n.shape[:-1])
        for cn in (c1, c2, c3, c0):
            d = np.sum(m * cn, axis=-1)
            sign = np.where(d < 0, -sign, sign)
            m = cn * np.where(d < 0, -1.0, 1.0)[..., None]
        count += int(np.sum(sign < 0))
    return count


def radial_profile(field_corr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = field_corr.shape[0]
    r1 = np.minimum(np.arange(n), n - np.arange(n))
    R = np.sqrt(r1[:, None, None] ** 2 + r1[None, :, None] ** 2 + r1[None, None, :] ** 2)
    rb = np.rint(R).astype(int)
    nb = n // 2 + 1
    s = np.bincount(rb.ravel(), weights=field_corr.ravel(), minlength=rb.max() + 1)[:nb]
    cnt = np.bincount(rb.ravel(), minlength=rb.max() + 1)[:nb]
    return np.arange(nb), s / np.maximum(cnt, 1)


def _crossing(r, c, level):
    for i in range(1, len(c)):
        if c[i] < level:
            return r[i - 1] + (c[i - 1] - level) / (c[i - 1] - c[i]) * (r[i] - r[i - 1])
    return float("nan")


def snapshot_stats(q5: np.ndarray, u: np.ndarray, dx: float = 1.0) -> dict:
    n = q5.shape[0]
    nvec, s = director_and_s(q5)
    Qf = full_q(q5)
    dQ = Qf - Qf.mean(axis=(0, 1, 2))
    FQ = np.fft.fftn(dQ, axes=(0, 1, 2))
    cq = np.fft.ifftn(np.sum(np.abs(FQ) ** 2, axis=(-2, -1))).real
    r, cqr = radial_profile(cq / cq.flat[0])
    Fu = np.fft.fftn(u, axes=(0, 1, 2))
    cu = np.fft.ifftn(np.sum(np.abs(Fu) ** 2, axis=-1)).real
    _, cur = radial_profile(cu / cu.flat[0])
    k1 = np.fft.fftfreq(n) * n
    K = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k1[None, None, :] ** 2)
    kb = np.rint(K).astype(int)
    E = np.bincount(kb.ravel(), weights=0.5 * np.sum(np.abs(Fu) ** 2, axis=-1).ravel() / n**6,
                    minlength=kb.max() + 1)[: n // 2 + 1]
    kk = np.arange(len(E)) * 2 * np.pi / (n * dx)
    npl = pierced_plaquettes(nvec)
    return dict(
        line_density=npl * dx / (1.5 * (n * dx) ** 3),
        mean_s=float(np.mean(s)),
        u_rms=float(np.sqrt(np.mean(np.sum(u**2, axis=-1)))),
        ell_q=float(_crossing(r, cqr, math.exp(-1))) * dx,
        ell_u=float(_crossing(r, cur, math.exp(-1))) * dx,
        k_centroid=float(np.sum(kk * E) / np.sum(E)) if np.sum(E) > 0 else float("nan"),
        spectrum=(E / E.sum()).tolist() if np.sum(E) > 0 else [],
    )


def block_stats(values: list[float], nblocks: int = 5) -> tuple[float, float]:
    """Mean and standard error from contiguous block means."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    nb = min(nblocks, len(v))
    blocks = [b.mean() for b in np.array_split(v, nb)]
    se = float(np.std(blocks, ddof=1) / math.sqrt(nb)) if nb > 1 else float("nan")
    return float(np.mean(v)), se


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1) + "\n")
