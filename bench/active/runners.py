"""Launch each code from a common initial field and read its snapshots back.

Every runner returns (wall_seconds, snapshots) where snapshots is a list of
(time, q5, u) in the units of active_lib.BASE, sorted by time; q5 has shape
(nx, ny, nz, 5) and u (nx, ny, nz, 3).

House style: British English, no em dashes.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

import active_lib as L

HERE = Path(__file__).resolve().parent
THREADS = os.environ.get("ACTIVE_THREADS", "8")


def _num(pattern: str, text: str) -> float:
    m = re.search(pattern, text)
    if m is None:
        raise RuntimeError(f"no match for {pattern!r} in the run's output")
    return float(m.group(1))


def _env(**kw):
    env = dict(os.environ)
    env.update({k: str(v) for k, v in kw.items()})
    return env


def run_volterra(exe: str, par: dict, ic: np.ndarray, model: str, dx: float, dt: float,
                 steps: int, snap: int, work: Path, log) -> tuple[float, list]:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / "p.json").write_text(json.dumps(L.volterra_params(par, dx, dt)))
    np.save(work / "ic.npy", np.ascontiguousarray(ic))
    out = subprocess.run([exe, str(work / "p.json"), str(work / "ic.npy"), model, str(steps), str(snap),
                          str(work / "out")], capture_output=True, text=True,
                         env=_env(RAYON_NUM_THREADS=THREADS))
    log(out.stdout.strip())
    if out.returncode != 0:
        log(out.stderr[-2000:])
        raise RuntimeError("volterra run failed")
    wall = _num(r"WALL_S (\S+)", out.stdout)
    snaps = [(0.0, ic, np.zeros(ic.shape[:3] + (3,)))]
    for f in sorted((work / "out").glob("q_*.npy")):
        st = int(f.stem.split("_")[1])
        uf = f.with_name(f"u_{st:06d}.npy")
        u = np.load(uf) if uf.exists() else np.zeros(ic.shape[:3] + (3,))
        snaps.append(((st + 1) * dt, np.load(f), u))
    return wall, snaps


def run_dedalus(py: str, par: dict, ic: np.ndarray, model: str, dx: float, t_end: float, dt: float,
                snap_t: float, work: Path, log, dealias: float = 1.5) -> tuple[float, list]:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / "p.json").write_text(json.dumps(L.dedalus_params(par, dx)))
    np.save(work / "ic.npy", np.ascontiguousarray(ic))
    out = subprocess.run([py, "-I", str(HERE / "dedalus_active.py"), str(work / "p.json"),
                          str(work / "ic.npy"), model, str(t_end), str(dt), str(snap_t),
                          str(work / "out"), str(dealias)], capture_output=True, text=True,
                         env=_env(OMP_NUM_THREADS=1, PYTHONWARNINGS="ignore"))
    log(out.stdout.strip().splitlines()[-1] if out.stdout.strip() else "")
    if out.returncode != 0:
        log(out.stderr[-2000:])
        raise RuntimeError("dedalus run failed")
    wall = _num(r"WALL_S (\S+)", out.stdout)
    snaps = [(0.0, ic, None)]
    for f in sorted((work / "out").glob("q_*.npy")):
        t = float(f.stem.split("_")[1])
        snaps.append((t, np.load(f), np.load(f.with_name("u_" + f.stem.split("_")[1] + ".npy"))))
    return wall, snaps


def run_ludwig(exe: str, par: dict, ic: np.ndarray, steps: int, io_freq: int, work: Path, log,
               h: float = 1.0, s: float = 1.0, threads: str | None = None) -> tuple[float, list]:
    """Ludwig restarted from `ic` at step `start` = io_freq with the fluid at
    rest. Snapshot time is (step - start) * s, velocities are scaled by h/s."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    shape = ic.shape[:3]
    start = io_freq
    L.ludwig_write_restart(work, start, ic)
    (work / "input").write_text(L.ludwig_input(par, shape, steps, start, io_freq, h, s))
    out = subprocess.run([exe], cwd=work, capture_output=True, text=True,
                         env=_env(OMP_NUM_THREADS=threads or THREADS))
    (work / "stdout").write_text(out.stdout)
    if out.returncode != 0 or "Ludwig finished normally" not in out.stdout:
        log(out.stdout[-2000:] + out.stderr[-2000:])
        raise RuntimeError("ludwig run failed")
    wall = _num(r"Time step loop:\s+\S+\s+\S+\s+(\S+)", out.stdout)
    log(f"ludwig Time step loop total {wall:.3f} s for {steps} steps on {shape}")
    snaps = [(0.0, ic, np.zeros(shape + (3,)))]
    for st in range(start + io_freq, start + steps + 1, io_freq):
        q = L.ludwig_read(work, "q", st, shape, 5)
        u = L.ludwig_read(work, "vel", st, shape, 3) * (h / s)
        snaps.append(((st - start) * s, q, u))
    for f in work.glob("dist-*"):
        f.unlink()
    return wall, snaps
