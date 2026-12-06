"""Active nematic comparison: volterra against Ludwig and Dedalus.

    run_active.py --results DIR --scratch DIR --volterra EXE --ludwig EXE
                  --dedalus-python PY [--quick] [--only NAME ...]

Parts (each writes bench/results/csv/active_<part>.csv and logs to stdout,
which run_all.sh appends to raw/active.log):

  dispersion   growth rate of the bend mode against wavenumber, three
               parameter sets (passive, active xi=0, active xi=0.7), each
               code against the linear theory of the model it solves
  fields       short-time field agreement from one smooth initial field:
               volterra at three resolutions against Dedalus solving
               volterra's equations, Ludwig at three resolutions against
               Dedalus solving Beris–Edwards, active and passive
  turbulence   time-averaged statistics of 3D active turbulence from
               independent random starts, volterra against Ludwig
  cost         collected from the other parts: wall time per simulated
               time unit

House style: British English, no em dashes.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import active_lib as L  # noqa: E402
import runners as R  # noqa: E402


def log(*a):
    print(*a, flush=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})


COST: list[dict] = []


def cost_row(code, part, grid, dt, sim_time, wall, threads, note=""):
    COST.append(dict(code=code, part=part, grid=grid, dt=dt, sim_time=sim_time, wall_s=wall,
                     s_per_time_unit=wall / sim_time, threads=threads, note=note))


# ---------------------------------------------------------------------------
# Linear stability
# ---------------------------------------------------------------------------

def part_dispersion(a, scratch: Path) -> list[dict]:
    nx, ny, nz = (128, 4, 4) if a.quick else (256, 4, 4)
    modes = list(range(1, 9)) if a.quick else list(range(1, 17))
    t_end = 1000 if a.quick else 4000
    t0, t1 = (300, 1000) if a.quick else (1500, 4000)
    io = 50
    sets = [("passive", 0.0, 0.0), ("active_xi0", 0.0025, 0.0), ("active_xi07", 0.0025, 0.7)]
    if a.quick:
        sets = sets[1:2]
    rows = []
    for name, zeta, xi in sets:
        par = dict(L.BASE, zeta=zeta, xi=xi)
        ic = L.ic_modes(par, nx, ny, nz, modes, 1e-6, seed=11)
        k = 2 * np.pi * np.array(modes) / nx
        log(f"@@ dispersion set={name} grid={nx}x{ny}x{nz} zeta={zeta} xi={xi} modes={modes[0]}..{modes[-1]} "
            f"fit_window={t0}..{t1}")
        res = {}
        wall, snaps = R.run_volterra(a.volterra, par, ic, "wet", 1.0, 1.0, t_end, io,
                                     scratch / f"disp_{name}_v", log)
        cost_row("volterra", "dispersion", f"{nx}x{ny}x{nz}", 1.0, t_end, wall, R.THREADS)
        res["volterra"] = snaps
        wall, snaps = R.run_ludwig(a.ludwig, par, ic, t_end, io, scratch / f"disp_{name}_l", log)
        cost_row("ludwig", "dispersion", f"{nx}x{ny}x{nz}", 1.0, t_end, wall, R.THREADS)
        res["ludwig"] = snaps
        if a.dedalus:
            wall, snaps = R.run_dedalus(a.dedalus, par, ic, "volterra", 1.0, t_end, 4.0, io,
                                        scratch / f"disp_{name}_d", log)
            cost_row("dedalus", "dispersion", f"{nx}x{ny}x{nz}", 4.0, t_end, wall, 1, "volterra model, RK443")
            res["dedalus"] = snaps
        meas = {}
        for code, snaps in res.items():
            times = np.array([t for t, _, _ in snaps])
            qxy = np.array([q[..., 1].mean(axis=(1, 2)) for _, q, _ in snaps])
            meas[code] = R_fit = L.fit_rates(times, qxy, modes, t0, t1)
            del R_fit
        for i, m in enumerate(modes):
            kk = float(k[i])
            th_v = L.bend_rate(par, kk, "volterra")
            th_vd = math.log(abs(1 + L.bend_rate(par, kk, "volterra", dx=1.0))) / 1.0
            th_be = L.bend_rate(par, kk, "be")
            th_bei = L.bend_rate(par, kk, "be", inertia=True)
            row = dict(set=name, zeta=zeta, xi=xi, mode=m, k=kk, theory_volterra=th_v,
                       theory_volterra_discrete=th_vd, theory_be_stokes=th_be, theory_be_inertia=th_bei,
                       volterra=float(meas["volterra"][i]), ludwig=float(meas["ludwig"][i]))
            if "dedalus" in meas:
                row["dedalus"] = float(meas["dedalus"][i])
            rows.append(row)
            log("  " + " ".join(f"{kk_}={vv:.4g}" if isinstance(vv, float) else f"{kk_}={vv}"
                                for kk_, vv in row.items()))
    return rows


# ---------------------------------------------------------------------------
# Field agreement from a smooth initial condition
# ---------------------------------------------------------------------------

def rel_l2(a_, b_):
    return float(np.linalg.norm(a_ - b_) / np.linalg.norm(b_))


def _at(snaps, t):
    for tt, q, u in snaps:
        if abs(tt - t) < 1e-6:
            return q, u
    raise KeyError(t)


def part_fields(a, scratch: Path) -> list[dict[str, Any]]:
    Lbox = 16.0
    t_end = 50.0 if a.quick else 200.0
    vgrids = [16, 32] if a.quick else [16, 32, 64]
    lgrids = [16, 32] if a.quick else [16, 32, 64]
    # Dedalus reference resolutions (coarse, fine) per model. Beris–Edwards has
    # about three times the nonlinear terms, so its reference is one step coarser.
    dres = ({"volterra": (12, 16), "be": (12, 16)} if a.quick
            else {"volterra": (24, 32), "be": (16, 24)})
    ddt = 1.0
    rows: list[dict[str, Any]] = []
    sets = [("active", 0.01, 0.7), ("passive", 0.0, 0.7)]
    if a.quick:
        sets = sets[:1]
    for name, zeta, xi in sets:
        par = dict(L.BASE, zeta=zeta, xi=xi)
        log(f"@@ fields set={name} box={Lbox} T={t_end} zeta={zeta} xi={xi}")
        refs = {}
        for model in ("volterra", "be"):
            dref_lo, dref = dres[model]
            for nn in (dref_lo, dref):
                ic = L.ic_smooth(par, nn, Lbox)
                dx = Lbox / nn
                wall, snaps = R.run_dedalus(a.dedalus, par, ic, model, dx, t_end, ddt, t_end,
                                            scratch / f"fld_{name}_d{model}{nn}", log)
                cost_row("dedalus", f"fields_{name}", f"{nn}^3", ddt, t_end, wall, 1, f"{model} model, RK443")
                refs[(model, nn)] = (_at(snaps, t_end), ic)
            (qh, uh), _ = refs[(model, dref)]
            (ql, ul), _ = refs[(model, dref_lo)]
            # Spectral interpolation of the coarse reference onto the fine grid.
            ql_f, ul_f = fourier_resample(ql, dref), fourier_resample(ul, dref)
            rows.append(dict(set=name, code=f"dedalus_{model}", n=dref_lo, dx=Lbox / dref_lo, against=f"dedalus_{model} n={dref}",
                             err_dq=rel_l2(ql_f - fourier_resample(refs[(model, dref_lo)][1], dref), qh - refs[(model, dref)][1]),
                             err_u=rel_l2(ul_f, uh) if np.linalg.norm(uh) > 0 else float("nan"), wall_s=float("nan")))
            log("  " + str(rows[-1]))
        # volterra (wet) against Dedalus with volterra's equations.
        for code, grids, model in (("volterra", vgrids, "volterra"), ("ludwig", lgrids, "be")):
            dref = dres[model][1]
            (qh, uh), ich = refs[(model, dref)]
            dq_ref_full = qh - ich
            for nn in grids:
                dx = Lbox / nn
                ic = L.ic_smooth(par, nn, Lbox)
                if code == "volterra":
                    dt = 0.1
                    steps = int(round(t_end / dt))
                    wall, snaps = R.run_volterra(a.volterra, par, ic, "wet", dx, dt, steps, steps,
                                                 scratch / f"fld_{name}_v{nn}", log)
                    q, u = snaps[-1][1], snaps[-1][2]
                    if zeta == 0.0:
                        wd, sd = R.run_volterra(a.volterra, par, ic, "dry", dx, dt, steps, steps,
                                                scratch / f"fld_{name}_vdry{nn}", log)
                        log(f"  volterra wet against dry at zeta=0, n={nn}: max |dQ| = {np.abs(sd[-1][1] - q).max():.3e}, "
                            f"max |u| = {np.abs(u).max():.3e}")
                        cost_row("volterra", f"fields_{name}", f"{nn}^3", dt, t_end, wd, R.THREADS, "dry runner")
                else:
                    h = dx
                    # Unit time step while the explicit Q update allows it
                    # (12 Gamma' kappa' < 2 with Gamma' = s Gamma, kappa' = kappa/h^2).
                    s = 1.0 if h >= 0.5 else 0.5
                    steps = int(round(t_end / s))
                    wall, snaps = R.run_ludwig(a.ludwig, par, ic, steps, steps, scratch / f"fld_{name}_l{nn}",
                                               log, h=h, s=s)
                    q, u = snaps[-1][1], snaps[-1][2]
                    dt = s
                    if not np.all(np.isfinite(q)):
                        log(f"  ludwig n={nn} h={h} s={s}: the run diverged (non-finite Q at T)")
                        rows.append(dict(set=name, code=code, n=nn, dx=dx, against=f"dedalus_{model} n={dref}",
                                         err_dq=float("nan"), err_u=float("nan"), wall_s=wall,
                                         u_max=float("nan"), note="diverged"))
                        continue
                cost_row(code, f"fields_{name}", f"{nn}^3", dt, t_end, wall, R.THREADS)
                # Compare on the coarser of the two grids by spectral resampling of both.
                m = min(nn, dref)
                dq = fourier_resample(q - ic, m)
                dref_m = fourier_resample(dq_ref_full, m)
                err_u = rel_l2(fourier_resample(u, m), fourier_resample(uh, m)) if np.linalg.norm(uh) > 0 else float("nan")
                rows.append(dict(set=name, code=code, n=nn, dx=dx, against=f"dedalus_{model} n={dref}",
                                 err_dq=rel_l2(dq, dref_m), err_u=err_u, wall_s=wall,
                                 u_max=float(np.abs(u).max())))
                log("  " + str(rows[-1]))
    # Observed orders between successive resolutions.
    for r in rows:
        prev = [p for p in rows if p["set"] == r["set"] and p["code"] == r["code"] and p["n"] == r["n"] // 2]
        if prev and r["code"] in ("volterra", "ludwig") and r["err_dq"] == r["err_dq"]:
            r["order_dq"] = math.log(prev[0]["err_dq"] / r["err_dq"]) / math.log(2)
            if r["err_u"] == r["err_u"] and prev[0]["err_u"] == prev[0]["err_u"]:
                r["order_u"] = math.log(prev[0]["err_u"] / r["err_u"]) / math.log(2)
    return rows


def fourier_resample(f: np.ndarray, m: int) -> np.ndarray:
    """Trigonometric interpolation of a periodic (n, n, n, c) field onto m^3."""
    n = f.shape[0]
    if n == m:
        return f
    F = np.fft.fftn(f, axes=(0, 1, 2))
    G = np.zeros((m, m, m) + f.shape[3:], complex)
    h = min(n, m) // 2
    idx = list(range(0, h)) + list(range(-h + 1, 0))
    ii = np.array(idx)
    G[np.ix_(ii % m, ii % m, ii % m)] = F[np.ix_(ii % n, ii % n, ii % n)]
    return np.fft.ifftn(G, axes=(0, 1, 2)).real * (m / n) ** 3


# ---------------------------------------------------------------------------
# Active turbulence statistics
# ---------------------------------------------------------------------------

def part_turbulence(a, scratch: Path) -> tuple[list[dict], list[dict]]:
    # (grid, seeds, T, burn-in): two independent starts at 32^3 and one 48^3
    # run per code as a check on the box size.
    configs = ([(24, [101], 3000, 1000)] if a.quick
               else [(32, [101, 202], 24000, 4000), (48, [303], 16000, 4000)])
    io = 250 if a.quick else 400
    par = dict(L.BASE, A0=0.1, kappa=0.02, zeta=a.turb_zeta, xi=0.0)
    rows, spectra = [], []
    for n, seeds, t_end, t_burn in configs:
        log(f"@@ turbulence grid={n}^3 A0={par['A0']} kappa={par['kappa']} zeta={par['zeta']} xi=0 "
            f"T={t_end} burn={t_burn} every={io} seeds={seeds}")
        for code in ("volterra", "ludwig"):
            for seed in seeds:
                ic = L.ic_random(par, n, seed)
                if code == "volterra":
                    wall, snaps = R.run_volterra(a.volterra, par, ic, "wet", 1.0, 1.0, t_end, io,
                                                 scratch / f"turb_v{n}_{seed}", log)
                else:
                    wall, snaps = R.run_ludwig(a.ludwig, par, ic, t_end, io, scratch / f"turb_l{n}_{seed}", log)
                cost_row(code, "turbulence", f"{n}^3", 1.0, t_end, wall, R.THREADS)
                series = []
                for t, q, u in snaps[1:]:
                    st = L.snapshot_stats(q, u)
                    st["t"] = t
                    series.append(st)
                    log(f"  {code} n={n} seed={seed} t={t:.0f} line_density={st['line_density']:.4g} "
                        f"u_rms={st['u_rms']:.4g} ell_q={st['ell_q']:.3g} ell_u={st['ell_u']:.3g} "
                        f"mean_s={st['mean_s']:.4g}")
                steady = [s_ for s_ in series if s_["t"] >= t_burn]
                row = dict(code=code, seed=seed, grid=f"{n}^3", samples=len(steady))
                for key in ("line_density", "u_rms", "ell_q", "ell_u", "k_centroid", "mean_s"):
                    mval, se = L.block_stats([s_[key] for s_ in steady])
                    row[key] = mval
                    row[key + "_se"] = se
                rows.append(row)
                spec = np.mean([s_["spectrum"] for s_ in steady], axis=0)
                for i, e in enumerate(spec):
                    spectra.append(dict(code=code, grid=f"{n}^3", seed=seed, k=2 * np.pi * i / n, E_norm=float(e)))
                del snaps
    return rows, spectra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--volterra", required=True)
    ap.add_argument("--ludwig", required=True)
    ap.add_argument("--dedalus-python", dest="dedalus", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--turb-zeta", dest="turb_zeta", type=float, default=0.01)
    a = ap.parse_args()
    res = Path(a.results) / "csv"
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    parts = a.only or ["dispersion", "fields", "turbulence"]
    log(f"@@ active start quick={int(a.quick)} threads={R.THREADS} parts={','.join(parts)}")
    t0 = time.time()
    if "dispersion" in parts:
        write_csv(res / "active_dispersion.csv", part_dispersion(a, scratch))
    if "fields" in parts and a.dedalus:
        write_csv(res / "active_fields.csv", part_fields(a, scratch))
    if "turbulence" in parts:
        rows, spectra = part_turbulence(a, scratch)
        write_csv(res / "active_turbulence.csv", rows)
        write_csv(res / "active_spectra.csv", spectra)
    write_csv(res / f"active_cost{'_' + '_'.join(a.only) if a.only else ''}.csv", COST)
    log(f"@@ active done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
