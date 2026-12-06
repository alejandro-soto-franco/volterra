#!/usr/bin/env python3
"""Machine record, raw-log collection and table rendering for bench/run_all.sh.

    report.py machine --out DIR ...   write machine.json and machine.txt
    report.py collect --results DIR   parse DIR/raw/*.log into DIR/csv/*.csv
    report.py render  --results DIR --template T --out F
                                      fill T from the CSVs and machine.json

Standard library only. Run it with `uv run --no-project python bench/report.py`
or any python3.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import re
import statistics
import subprocess
import sys
from pathlib import Path


def sh(cmd: str, cwd: str | None = None) -> str:
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd, timeout=60)
        return (r.stdout or "").strip()
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"unavailable ({exc})"


def git_state(path: str) -> dict:
    return {
        "sha": sh("git rev-parse --short HEAD", path),
        "branch": sh("git rev-parse --abbrev-ref HEAD", path),
        "dirty": bool(sh("git status --porcelain --untracked-files=no", path)),
    }


# ---------------------------------------------------------------------------
# machine
# ---------------------------------------------------------------------------


def cmd_machine(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lscpu = sh("lscpu")
    model = re.search(r"Model name:\s*(.+)", lscpu)
    cores = re.search(r"Core\(s\) per socket:\s*(\d+)", lscpu)
    sockets = re.search(r"Socket\(s\):\s*(\d+)", lscpu)
    mem_kb = int(re.search(r"MemTotal:\s*(\d+)", Path("/proc/meminfo").read_text()).group(1))
    gpu = sh("nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader")
    gpu_name, gpu_driver, gpu_mem, gpu_cc = [x.strip() for x in (gpu.split(",") + [""] * 4)[:4]]
    nvcc = sh("nvcc --version | grep release")
    fedora = sh("cat /etc/fedora-release")
    cuda_rustc = sh("rustc -V", str(Path(a.root) / "volterra-cuda"))
    info = {
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "cpu": model.group(1).strip() if model else platform.processor(),
        "cores": int(cores.group(1)) * int(sockets.group(1)) if cores and sockets else None,
        "threads": os.cpu_count(),
        "ram_gib": round(mem_kb / 1024 / 1024, 1),
        "gpu": gpu_name,
        "gpu_memory": gpu_mem,
        "gpu_compute_capability": gpu_cc,
        "driver": gpu_driver,
        "cuda_toolkit": nvcc,
        "kernel": platform.release(),
        "os": fedora,
        "rustc_workspace": sh("rustc -V", a.root),
        "rustc_volterra_cuda": cuda_rustc,
        "mpirun": sh("mpirun --version | head -1"),
        "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "power_profile": sh("powerprofilesctl get 2>/dev/null"),
        "ac_online": sh("cat /sys/class/power_supply/AC*/online /sys/class/power_supply/ADP*/online 2>/dev/null | head -1"),
        "volterra": git_state(a.root),
        "open_qmin": git_state(a.oqmin),
        "ludwig": git_state(str(Path(a.ludwig).parent.parent)) if Path(a.ludwig).exists() else None,
        "gpu_other_apps_at_start": sh("nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader"),
        "load_average_at_start": sh("cut -d' ' -f1-3 /proc/loadavg"),
    }
    (out / "machine.json").write_text(json.dumps(info, indent=2) + "\n")
    lines = [f"{k}: {v}" for k, v in info.items()]
    (out / "machine.txt").write_text("\n".join(lines) + "\n")




def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("machine")
    m.add_argument("--out", required=True)
    m.add_argument("--root", required=True)
    m.add_argument("--oqmin", required=True)
    m.add_argument("--oqmin-cuda-bin", required=True)
    m.add_argument("--ludwig", required=True)
    m.set_defaults(fn=cmd_machine)
    c = sub.add_parser("collect")
    c.add_argument("--results", required=True)
    c.set_defaults(fn=lambda a: cmd_collect(a))
    r = sub.add_parser("render")
    r.add_argument("--results", required=True)
    r.add_argument("--template", required=True)
    r.add_argument("--out", required=True)
    r.set_defaults(fn=lambda a: cmd_render(a))
    args = ap.parse_args()
    args.fn(args)



# ---------------------------------------------------------------------------
# collect: raw logs to CSV
# ---------------------------------------------------------------------------

RUN_FIELDS = [
    "section", "code", "device", "kind", "preset", "n", "ranks", "threads", "steps",
    "target", "rep", "time_s", "t_min", "t_max", "force_max", "us_site_step",
    "proc_wall_s", "rss_kb", "converged",
]
NUM = r"([-+0-9.eE]+)"


def split_blocks(text: str):
    """Yield (header dict, body lines) for each `@@ run` block, and notes."""
    blocks, notes = [], []
    cur = None
    for line in text.splitlines():
        if line.startswith("@@ "):
            kv = dict(re.findall(r"(\w+)=(\S+)", line[3:]))
            if line.startswith("@@ run "):
                cur = (kv, [])
                blocks.append(cur)
            else:
                notes.append(line[3:])
                cur = None if "gpu_check" not in line else cur
        elif cur is not None:
            cur[1].append(line)
    return blocks, notes


def kvs(line: str) -> dict:
    return dict(re.findall(r"(\w+)=([^\s,\]]+)", line))


def fnum(x):
    try:
        return float(str(x).rstrip("s"))
    except (TypeError, ValueError):
        return None


def time_line(body):
    for ln in body:
        m = re.match(r"TIME wall=([\d.]+) rss_kb=(\d+)", ln)
        if m:
            return float(m.group(1)), int(m.group(2))
    return None, None


def parse_block(section, hdr, body):
    code = hdr.get("code", "")
    base = {k: hdr.get(k, "") for k in ("device", "kind", "preset", "n", "ranks", "threads", "steps", "target", "rep")}
    base["section"] = section
    base["code"] = code
    base["ranks"] = base["ranks"] or "1"
    wall, rss = time_line(body)
    rows = []
    text = "\n".join(body)
    if code == "openqmin":
        it = re.search(r"fire iterations (\d+)", text)
        mt = re.search(r"^min  time " + NUM, text, re.M)
        fm = re.search(r"minimized to " + NUM, text)
        if it and mt:
            r = dict(base)
            r.update(kind="fire", steps=it.group(1), time_s=mt.group(1), force_max=fm.group(1) if fm else "",
                     proc_wall_s=wall or "", rss_kb=rss or "")
            if hdr.get("n_steps"):
                n = float(r["n"]) ** 3
                r["us_site_step"] = float(r["time_s"]) * 1e6 / (n * float(r["steps"]))
            rows.append(r)
    elif code == "volterra" and hdr.get("phase") in ("matched",):
        for ln in body:
            m = re.match(r"\[matched/(.+?)\] GPU FIRE literal .* rep=(\d+) N=(\d+) steps=(\d+) force_max=" + NUM + r" wall=" + NUM + "s", ln)
            if m:
                r = dict(base)
                name = m.group(1)
                r.update(preset="tuned" if "matched_tuned" in name else "defaults", kind="fire", rep=m.group(2),
                         n=m.group(3), steps=m.group(4), force_max=m.group(5), time_s=m.group(6),
                         target="1e-3", ranks="1", threads="gpu")
                rows.append(r)
    elif code == "volterra" and hdr.get("phase") == "bookkeeping":
        for ln in body:
            m = re.match(r"\[bookkeeping\] (split|fused)\s+N=(\d+) steps=(\d+) wall min=" + NUM + "s mean=" + NUM + "s max=" + NUM + "s", ln)
            if m:
                r = dict(base)
                r.update(preset="tuned", kind=m.group(1), n=m.group(2), steps=m.group(3), t_min=m.group(4),
                         time_s=m.group(5), t_max=m.group(6), target="1e-3", threads="gpu", ranks="1")
                rows.append(r)
    elif code == "volterra" and hdr.get("phase") == "throughput" or (code == "volterra" and hdr.get("what") == "memory" and hdr.get("device") == "gpu"):
        for ln in body:
            m = re.match(r"\[throughput\] N=(\d+) rep=(\d+) steps=(\d+) wall=" + NUM + "s us_site_step=" + NUM, ln)
            if m:
                r = dict(base)
                r.update(preset="tuned", kind="fire", n=m.group(1), rep=m.group(2), steps=m.group(3),
                         time_s=m.group(4), us_site_step=m.group(5), threads="gpu")
                if hdr.get("what") == "memory":
                    r.update(proc_wall_s=wall or "", rss_kb=rss or "")
                rows.append(r)
    elif code == "volterra" and any(ln.startswith("BENCH ") for ln in body):
        for ln in body:
            if not ln.startswith("BENCH "):
                continue
            mode = ln.split()[1]
            d = kvs(ln)
            r = dict(base)
            r.update(kind={"fire-target": "fire", "euler-target": "euler", "fire-steps": "fire",
                           "euler-steps": "euler", "runner-steps": "runner"}[mode],
                     preset=d.get("preset", hdr.get("preset", "")), n=d.get("n", ""), threads=d.get("threads", ""),
                     rep=d.get("rep", ""), steps=d.get("steps", ""), target=d.get("target", hdr.get("target", "")),
                     time_s=d.get("wall", ""), force_max=d.get("force_max", ""),
                     us_site_step=d.get("us_site_step", ""), converged=d.get("converged", ""))
            if mode == "euler-target":
                r["target"] = "1e-3"
            if hdr.get("what") == "memory":
                r.update(proc_wall_s=wall or "", rss_kb=rss or "")
            rows.append(r)
    elif code == "ludwig":
        m = re.search(r"Time step loop:\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM, text)
        if m:
            r = dict(base)
            n = float(hdr["n"]) ** 3
            steps = float(hdr["steps"])
            r.update(kind="lb", time_s=m.group(3), us_site_step=float(m.group(3)) * 1e6 / (n * steps),
                     proc_wall_s=wall or "", rss_kb=rss or "", device="cpu")
            rows.append(r)
    return rows


def parse_kernels(text):
    out = []
    for ln in text.splitlines():
        m = re.match(r"roofline: measured achieved bandwidth .* = " + NUM + " GB/s", ln)
        if m: out.append(("bandwidth", m.group(1), "GB/s"))
        m = re.match(r"roofline: mean kernel launch overhead .* = " + NUM + " us", ln)
        if m: out.append(("launch_overhead", m.group(1), "us"))
        m = re.match(r"roofline: mean host-to-device upload.* = " + NUM + " us", ln)
        if m: out.append(("h2d_upload", m.group(1), "us"))
        m = re.match(r"roofline: derived floor .*no reset\) = " + NUM + r" ms; .*\(reset\) = " + NUM + " ms", ln)
        if m:
            out.append(("floor_no_reset", m.group(1), "ms")); out.append(("floor_reset", m.group(2), "ms"))
        m = re.match(r"\[kernels\] (split|force_fused_aos|force_fused_soa).* = " + NUM + " ms", ln)
        if m: out.append(("kernel_" + m.group(1), m.group(2), "ms"))
    return out


def parse_braid(section_text):
    rows = []
    blocks, _ = split_blocks(section_text)
    for hdr, body in blocks:
        kind = hdr.get("kind")
        rep = hdr.get("rep", "")
        cfg = None
        if kind == "braid_native":
            for ln in body:
                m = re.match(r"=== (\w+) \((\d+) defects\)", ln)
                if m: cfg = m.group(1)
                m = re.match(r"\s+detection:\s+" + NUM + r" ms total,\s+" + NUM + r" us/frame,\s+" + NUM + " ns/site", ln)
                if m and cfg:
                    rows.append(dict(path="native", config=cfg, rep=rep, det_ms=m.group(1), us_frame=m.group(2), ns_site=m.group(3)))
                m = re.match(r"\s+track\+word:\s+" + NUM + " ms", ln)
                if m and cfg:
                    rows[-1]["word_ms"] = m.group(1)
        elif kind == "braid_python":
            cur = {}
            for ln in body:
                m = re.match(r"=== (\w+) \((\d+) defects\)", ln)
                if m: cfg = m.group(1)
                m = re.match(r"detection \(total\)\s+" + NUM + r" ms\s+" + NUM + " ms", ln)
                if m: cur["det"] = (m.group(1), m.group(2))
                m = re.match(r"track\+word \(total\)\s+" + NUM + r" ms\s+" + NUM + " ms", ln)
                if m: cur["word"] = (m.group(1), m.group(2))
                m = re.match(r"\s+volterra:\s+" + NUM + r" us/frame detection,\s+" + NUM + " ns/site", ln)
                if m: cur["v"] = (m.group(1), m.group(2))
                m = re.match(r"\s+python:\s+" + NUM + r" us/frame detection,\s+" + NUM + " ns/site", ln)
                if m: cur["p"] = (m.group(1), m.group(2))
                m = re.match(r"\s+braid words match: (\w+)", ln)
                if m and cfg and {"det", "word", "v", "p"} <= cur.keys():
                    rows.append(dict(path="pyo3", config=cfg, rep=rep, det_ms=cur["det"][0], us_frame=cur["v"][0],
                                     ns_site=cur["v"][1], word_ms=cur["word"][0], words_match=m.group(1)))
                    rows.append(dict(path="python", config=cfg, rep=rep, det_ms=cur["det"][1], us_frame=cur["p"][0],
                                     ns_site=cur["p"][1], word_ms=cur["word"][1], words_match=m.group(1)))
                    cur = {}
    return rows


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def cmd_collect(a: argparse.Namespace) -> None:
    res = Path(a.results)
    raw = res / "raw"
    notes, startup, kernels = [], [], []
    for sec in ("matched", "throughput", "kernels", "scaling", "memory", "convergence", "braid", "ludwig"):
        p = raw / f"{sec}.log"
        if not p.exists():
            continue
        text = p.read_text(errors="replace")
        blocks, sec_notes = split_blocks(text)
        rows = []
        for hdr, body in blocks:
            rows += parse_block(sec, hdr, body)
            btxt = "\n".join(body)
            if hdr.get("code") == "volterra" and "device" in hdr and hdr.get("device") == "gpu":
                m = re.search(r"phase: CUDA context \+ module load\s+" + NUM + "s", btxt)
                if m:
                    startup.append(dict(section=sec, phase=hdr.get("phase", hdr.get("what", "")), ctx_s=m.group(1)))
            if "ALL VALIDATION PASSED" in btxt:
                notes.append(dict(section=sec, note=f"validation passed ({hdr.get('phase', '')})"))
            if "validation FAILED" in btxt or "disagrees with CPU" in btxt:
                notes.append(dict(section=sec, note=f"VALIDATION FAILED ({hdr.get('phase', '')})"))
            kernels += parse_kernels(btxt) if sec == "kernels" and hdr.get("phase") in ("roofline", "kernels", "roofline_startup") else []
        for n in sec_notes:
            if "skipped_row=1" in n or "load_ok=0" in n or "mpi_probe_rc=" in n and "mpi_probe_rc=0" not in n or "exit_code" in n \
                    or "allow_busy" in n and False:
                notes.append(dict(section=sec, note=n))
        if sec == "braid":
            write_csv(res / "csv" / "braid.csv", ["path", "config", "rep", "det_ms", "us_frame", "ns_site", "word_ms", "words_match"], parse_braid(text))
        else:
            write_csv(res / "csv" / f"{sec}.csv", RUN_FIELDS, rows)
    write_csv(res / "csv" / "kernels.csv", ["name", "value", "unit"], [dict(name=n, value=v, unit=u) for n, v, u in kernels])
    write_csv(res / "csv" / "startup.csv", ["section", "phase", "ctx_s"], startup)
    write_csv(res / "csv" / "notes.csv", ["section", "note"], notes)
    print(f"collected into {res / 'csv'}")



# ---------------------------------------------------------------------------
# render: CSV to markdown
# ---------------------------------------------------------------------------


def load(res: Path, name: str) -> list[dict]:
    p = res / "csv" / f"{name}.csv"
    if not p.exists():
        return []
    with p.open() as fh:
        return list(csv.DictReader(fh))


def sel(rows, **kw):
    out = []
    for r in rows:
        if all(str(r.get(k, "")) == str(v) for k, v in kw.items()):
            out.append(r)
    return out


class Agg:
    def __init__(self, rows, field="time_s"):
        vals = [float(r[field]) for r in rows if r.get(field) not in ("", None)]
        self.n = len(vals)
        self.vals = vals
        if vals:
            self.mean, self.min, self.max = statistics.mean(vals), min(vals), max(vals)
        else:
            self.mean = self.min = self.max = float("nan")
        # Aggregated rows (bookkeeping) carry their own spread.
        mins = [float(r["t_min"]) for r in rows if r.get("t_min") not in ("", None)]
        maxs = [float(r["t_max"]) for r in rows if r.get("t_max") not in ("", None)]
        self.aggregated = bool(mins and maxs and field == "time_s")
        if self.aggregated:
            self.min, self.max = min(mins), max(maxs)
        self.steps = sorted({int(float(r["steps"])) for r in rows if r.get("steps") not in ("", None)})
        self.rss = [float(r["rss_kb"]) for r in rows if r.get("rss_kb") not in ("", None)]
        self.wall = [float(r["proc_wall_s"]) for r in rows if r.get("proc_wall_s") not in ("", None)]

    @property
    def steps_s(self):
        return "/".join(str(x) for x in self.steps) if self.steps else "n/a"

    def fmt(self, d=4):
        if not self.vals and not self.n:
            return "not measured"
        return f"{self.mean:.{d}f}"


def md_table(header, rows, align=None):
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = ["---:" if a == "r" else ":---" for a in align]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def f(x, d=4):
    return "n/a" if x != x else f"{x:.{d}f}"


def build_values(res: Path):
    V: dict[str, str] = {}
    T: dict[str, str] = {}
    mach = json.loads((res / "machine.json").read_text())
    notes = load(res, "notes")
    raw_text = "".join(p.read_text(errors="replace") for p in sorted((res / "raw").glob("*.log")))
    n_free = len(re.findall(r"gpu_check=free", raw_text))
    n_busy = len(re.findall(r"gpu_check=busy", raw_text))
    n_skip = len(re.findall(r"gpu_check=skipped_allow_busy", raw_text))
    if n_skip:
        V["gpu_check_text"] = "The checks were disabled for this run (`BENCH_ALLOW_BUSY_GPU`), so the GPU numbers are not valid."
    elif n_busy:
        V["gpu_check_text"] = f"{n_busy} of {n_free + n_busy} checks found it busy, and the script skipped those rows."
    else:
        V["gpu_check_text"] = f"All {n_free} checks in this run found it free."

    # -- machine line
    m_cuda = re.search(r"release ([0-9.]+)", mach["cuda_toolkit"])
    cuda_ver = m_cuda.group(1) if m_cuda else "unknown"
    V["machine_line"] = (
        f"{mach['cpu']} ({mach['threads']} threads, {mach['cores']} cores), {mach['ram_gib']:.0f} GiB RAM, "
        f"{mach['gpu']} ({mach['gpu_memory']}, compute capability {mach['gpu_compute_capability']}, driver {mach['driver']}), "
        f"CUDA toolkit {cuda_ver}, "
        f"{mach['os']}, Linux {mach['kernel']}, {mach['rustc_workspace'].split(' (')[0]} "
        f"(volterra-cuda: {mach['rustc_volterra_cuda'].split(' (')[0]}), {mach['mpirun'].replace('mpirun (Open MPI)', 'Open MPI')}"
    )
    V["date"] = mach["date"][:10]
    V["volterra_sha"] = mach["volterra"]["sha"]
    V["volterra_base"] = mach["volterra"].get("base", mach["volterra"]["sha"])
    V["ludwig_sha"] = (mach.get("ludwig") or {}).get("sha", "n/a")
    V["oqmin_sha"] = mach["open_qmin"]["sha"]
    V["oqmin_branch"] = mach["open_qmin"]["branch"]
    V["threads"] = str(mach["threads"])

    # -- 1 matched
    m = load(res, "matched")
    oq_gpu_t = Agg(sel(m, code="openqmin", device="gpu", preset="tuned"))
    oq_gpu_d = Agg(sel(m, code="openqmin", device="gpu", preset="defaults"))
    oq_cpu_t = Agg([r for r in sel(m, code="openqmin", device="cpu", preset="tuned") if r["ranks"] == "1"])
    oq_cpu_d = Agg([r for r in sel(m, code="openqmin", device="cpu", preset="defaults") if r["ranks"] == "1"])
    v_gpu_t = Agg(sel(m, code="volterra", device="gpu", preset="tuned", kind="fire"))
    v_gpu_d = Agg(sel(m, code="volterra", device="gpu", preset="defaults", kind="fire"))
    v_split = Agg(sel(m, code="volterra", device="gpu", kind="split"))
    v_fused = Agg(sel(m, code="volterra", device="gpu", kind="fused"))
    # The bookkeeping phase prints its own mean, min and max over the same
    # number of repeats as the matched phase; count them from there.
    v_split.n = v_fused.n = v_gpu_t.n if v_gpu_t.n else 0
    v_cpu = {t: Agg(sel(m, code="volterra", device="cpu", preset="tuned", threads=str(t))) for t in (1, 16, 32)}
    v_cpu_d = {t: Agg(sel(m, code="volterra", device="cpu", preset="defaults", threads=str(t))) for t in (1, 16)}
    best_t = min((t for t in v_cpu if v_cpu[t].n), key=lambda t: v_cpu[t].mean, default=None)
    V["gpu_ratio"] = f(oq_gpu_t.mean / v_gpu_t.mean, 2) if v_gpu_t.n and oq_gpu_t.n else "n/a"
    V["gpu_ratio_defaults"] = f(oq_gpu_d.mean / v_gpu_d.mean, 2) if v_gpu_d.n and oq_gpu_d.n else "n/a"
    if best_t:
        V["cpu_best_threads"] = str(best_t)
        V["cpu_ratio"] = f(oq_cpu_t.mean / v_cpu[best_t].mean, 2)
        V["cpu_ratio_1t"] = f(oq_cpu_t.mean / v_cpu[1].mean, 2) if v_cpu[1].n else "n/a"
    gains = [x for x in (oq_gpu_d.mean / oq_gpu_t.mean, v_gpu_d.mean / v_gpu_t.mean, oq_cpu_d.mean / oq_cpu_t.mean,
                         v_cpu_d[16].mean / v_cpu[16].mean) if x == x]
    V["tuning_gain_range"] = f"{min(gains):.1f} to {max(gains):.1f}" if gains else "n/a"
    V["fused_vs_split"] = f(100 * (v_split.mean - v_fused.mean) / v_split.mean, 1) if v_split.n and v_fused.n else "n/a"

    def row(code, cfg, consts, a: Agg, d=4):
        if not a.n:
            return [code, cfg, consts, "not measured", "", "", "", ""]
        return [code, cfg, consts, a.steps_s, f(a.mean, d), f(a.min, d), f(a.max, d), a.n]

    oqt = "`deltaTInc=2.0, alphaDec=0.99, nMin=0`"
    vt = "`deltaTInc=2.5, alphaDec=0.7, nMin=0`"
    oqd = "`deltaTInc=1.1, alphaDec=0.9, nMin=4`"
    hdr = ["Code", "Configuration", "FIRE constants", "Steps", "Mean (s)", "Min (s)", "Max (s)", "Repeats"]
    T["matched_tuned"] = md_table(hdr, [
        row("open-Qmin", "GPU", oqt, oq_gpu_t),
        row("volterra", "GPU, fused bookkeeping", vt, v_gpu_t),
        row("volterra", "GPU, split bookkeeping", vt, v_split),
        row("open-Qmin", "CPU, 1 rank", oqt, oq_cpu_t),
        *[row("volterra", f"CPU, {t} thread{'s' if t > 1 else ''}", vt, v_cpu[t]) for t in (32, 16, 1)],
    ], ["l", "l", "l", "r", "r", "r", "r", "r"])
    T["matched_defaults"] = md_table(hdr, [
        row("open-Qmin", "GPU", oqd, oq_gpu_d),
        row("volterra", "GPU", oqd, v_gpu_d),
        row("open-Qmin", "CPU, 1 rank", oqd, oq_cpu_d),
        row("volterra", "CPU, 16 threads", oqd, v_cpu_d[16]),
        row("volterra", "CPU, 1 thread", oqd, v_cpu_d[1]),
    ], ["l", "l", "l", "r", "r", "r", "r", "r"])
    mpi_rows = []
    for ranks in (1, 2, 4, 8, 16):
        a = Agg([r for r in sel(m, code="openqmin", device="cpu", preset="tuned") if r["ranks"] == str(ranks)])
        mpi_rows.append([ranks, a.steps_s, f(a.mean, 3) if a.n else "not measured"])
    measured_mpi = any(r[2] != "not measured" for r in mpi_rows[1:])
    V["mpi_measured"] = "yes" if measured_mpi else "no"
    if measured_mpi:
        T["mpi"] = md_table(["MPI ranks", "Steps", "Mean (s)"], mpi_rows)
        V["mpi_text"] = "open-Qmin's MPI runs decompose the same 100^3 grid over the listed ranks (`-l`, `--Lx`, `--Ly` and `--Lz` set the per-rank box)."
    else:
        T["mpi"] = ""
        V["mpi_text"] = ("The MPI rank sweep did not run. Every `mpirun` launch of open-Qmin hung while the ranks opened a connection to the "
                         "PMIx server over the machine's Ethernet address, a connection that times out inside the environment that ran this "
                         "benchmark. `run_all.sh` probes `mpirun` first, skips the rank rows when the probe fails, and runs them where it works. "
                         "The one-rank rows above are the open-Qmin CPU figures.")
    bk = (res / "raw" / "matched.log").read_text(errors="replace") if (res / "raw" / "matched.log").exists() else ""
    mdiff = re.search(r"max\|Q_split - Q_fused\| = (\S+)", bk)
    V["fused_split_diff"] = mdiff.group(1) if mdiff else "n/a"
    vals_ = [float(x) for x in re.findall(r"max\|Q_cpu-Q_gpu\|=(\S+)", bk)]
    V["validation_max_diff"] = f"{max(vals_):.1e}" if vals_ else "n/a"
    V["validation_checks"] = str(len(vals_))
    V["gpu_tuned_steps"] = f"{oq_gpu_t.steps_s} (open-Qmin), {v_gpu_t.steps_s} (volterra)"
    V["oq_gpu_t"] = f(oq_gpu_t.mean); V["v_gpu_t"] = f(v_gpu_t.mean)
    V["oq_cpu_t"] = f(oq_cpu_t.mean); V["v_cpu_best"] = f(v_cpu[best_t].mean) if best_t else "n/a"
    V["v_cpu_1t"] = f(v_cpu[1].mean)
    V["v_cpu_16"] = f(v_cpu[16].mean); V["v_cpu_32"] = f(v_cpu[32].mean)
    V["oq_gpu_d"] = f(oq_gpu_d.mean); V["v_gpu_d"] = f(v_gpu_d.mean)
    V["oq_cpu_d"] = f(oq_cpu_d.mean); V["v_cpu_d16"] = f(v_cpu_d[16].mean)
    V["cpu_ratio_d"] = f(oq_cpu_d.mean / v_cpu_d[16].mean, 2) if v_cpu_d[16].n and oq_cpu_d.n else "n/a"
    V["cpu_ratio_d_1t"] = f(oq_cpu_d.mean / v_cpu_d[1].mean, 2) if v_cpu_d[1].n and oq_cpu_d.n else "n/a"
    V["v_cpu_d1"] = f(v_cpu_d[1].mean)
    V["oq_steps_d_cpu"] = oq_cpu_d.steps_s; V["v_steps_d_cpu"] = v_cpu_d[16].steps_s
    V["oq_steps_t_gpu"] = oq_gpu_t.steps_s; V["v_steps_t"] = v_gpu_t.steps_s
    V["oq_steps_d_gpu"] = oq_gpu_d.steps_s; V["v_steps_d"] = v_gpu_d.steps_s
    V["oq_steps_t_cpu"] = oq_cpu_t.steps_s

    # -- 2 throughput
    t = load(res, "throughput")
    ns = sorted({int(r["n"]) for r in t if r["n"]})
    trows = []
    thr = {}
    for n in ns:
        cells = []
        def us(rows):
            a = Agg(rows, "us_site_step")
            return a
        a_e = us(sel(t, code="volterra", device="cpu", kind="euler", n=n))
        a_f = us([r for r in sel(t, code="volterra", device="cpu", kind="fire", n=n)])
        a_g = us(sel(t, code="volterra", device="gpu", n=n))
        a_oc = us(sel(t, code="openqmin", device="cpu", n=n))
        a_og = us(sel(t, code="openqmin", device="gpu", n=n))
        thr[n] = (a_e, a_f, a_g, a_oc, a_og)
        steps = Agg(sel(t, code="volterra", device="cpu", kind="euler", n=n)).steps_s
        trows.append([n, f"{n**3:,}", steps] + [f(x.mean, 4) if x.vals else "n/a" for x in (a_e, a_f, a_g, a_oc, a_og)])
    T["throughput"] = md_table(
        ["N", "Sites", "Steps", "volterra CPU Euler", "volterra CPU FIRE", "volterra GPU FIRE", "open-Qmin CPU FIRE", "open-Qmin GPU FIRE"], trows)
    if 100 in thr:
        e, fi, g, oc, og = thr[100]
        V["thr100_gpu_ratio"] = f(og.mean / g.mean, 2) if g.vals and og.vals else "n/a"
        V["thr100_cpu_ratio"] = f(oc.mean / fi.mean, 2) if fi.vals and oc.vals else "n/a"
        V["thr100_euler"] = f(e.mean, 4); V["thr100_fire"] = f(fi.mean, 4)
        V["thr100_vgpu"] = f(g.mean, 4); V["thr100_oc"] = f(oc.mean, 4); V["thr100_og"] = f(og.mean, 4)
    run = Agg(sel(t, code="volterra", device="cpu", kind="runner"), "us_site_step")
    V["runner_us"] = f(run.mean, 3) if run.vals else "n/a"
    if run.vals and 100 in thr and thr[100][0].vals:
        V["runner_ratio"] = f(run.mean / thr[100][0].mean, 0)
    gpu_ratios = [(n, thr[n][4].mean / thr[n][2].mean) for n in ns if thr[n][2].vals and thr[n][4].vals]
    cpu_ratios = [(n, thr[n][3].mean / thr[n][1].mean) for n in ns if thr[n][1].vals and thr[n][3].vals]
    V["thr_gpu_ratio_range"] = f"{min(r for _, r in gpu_ratios):.2f} to {max(r for _, r in gpu_ratios):.2f}" if gpu_ratios else "n/a"
    V["thr_cpu_ratio_range"] = f"{min(r for _, r in cpu_ratios):.2f} to {max(r for _, r in cpu_ratios):.2f}" if cpu_ratios else "n/a"
    V["thr_gpu_ratio_by_n"] = ", ".join(f"N={n}: {r:.2f}" for n, r in gpu_ratios)
    V["thr_cpu_ratio_by_n"] = ", ".join(f"N={n}: {r:.2f}" for n, r in cpu_ratios)

    # -- 3 kernels
    k = {r["name"]: float(r["value"]) for r in load(res, "kernels")}
    kn = load(res, "kernels")
    def kagg(name):
        vals = [float(r["value"]) for r in kn if r["name"] == name]
        return statistics.mean(vals) if vals else float("nan"), len(vals)
    bw, nbw = kagg("bandwidth")
    T["kernels"] = md_table(["Quantity", "Mean", "Samples"], [
        ["Achieved copy bandwidth (GB/s)", f(bw, 1), nbw],
        ["Kernel launch overhead (us)", f(kagg("launch_overhead")[0], 2), kagg("launch_overhead")[1]],
        ["Host-to-device upload, N=100 field, 40 MB (ms)", f(kagg("h2d_upload")[0] / 1e3, 2), kagg("h2d_upload")[1]],
        ["Bandwidth floor per iteration, no reset (ms)", f(kagg("floor_no_reset")[0], 3), kagg("floor_no_reset")[1]],
        ["Split force pair, trq2 and force (ms per launch)", f(kagg("kernel_split")[0], 3), kagg("kernel_split")[1]],
        ["Fused AoS force kernel (ms per launch)", f(kagg("kernel_force_fused_aos")[0], 3), kagg("kernel_force_fused_aos")[1]],
        ["Fused SoA force kernel (ms per launch)", f(kagg("kernel_force_fused_soa")[0], 3), kagg("kernel_force_fused_soa")[1]],
    ])
    V["bw"] = f(bw, 0)
    sp, fa, fs = kagg("kernel_split")[0], kagg("kernel_force_fused_aos")[0], kagg("kernel_force_fused_soa")[0]
    V["fused_kernel_gain"] = f(100 * (sp - fa) / sp, 1) if sp == sp and fa == fa else "n/a"
    V["soa_vs_aos"] = f(100 * (fs - fa) / fa, 1) if fs == fs and fa == fa else "n/a"
    V["h2d_ms"] = f(kagg("h2d_upload")[0] / 1e3, 2)
    V["h2d_pct"] = f(100 * kagg("h2d_upload")[0] / 1e3 / (v_gpu_t.mean * 1e3), 1) if v_gpu_t.n else "n/a"
    V["launch_us"] = f(kagg("launch_overhead")[0], 2)
    V["floor_ms"] = f(kagg("floor_no_reset")[0], 2)
    # measured per-iteration time: tuned GPU run time over its steps
    if v_gpu_t.n and v_gpu_t.steps:
        V["gpu_ms_per_step"] = f(v_gpu_t.mean / v_gpu_t.steps[0] * 1e3, 2)

    # -- 4 scaling
    s = load(res, "scaling")
    srows = []
    base_e = Agg(sel(s, kind="euler", threads="1"), "us_site_step")
    base_f = Agg(sel(s, kind="fire", threads="1"))
    sc = {}
    for th in sorted({int(r["threads"]) for r in s if r["threads"]}):
        e = Agg(sel(s, kind="euler", threads=str(th)), "us_site_step")
        fi = Agg(sel(s, kind="fire", threads=str(th)))
        sc[th] = (e, fi)
        srows.append([th, f(e.mean, 4), f(base_e.mean / e.mean, 1) + "x", f(fi.mean, 4), f(base_f.mean / fi.mean, 1) + "x", fi.steps_s])
    T["scaling"] = md_table(["Threads", "Euler (us/site/step)", "Euler speedup", "FIRE to 1e-3 (s)", "FIRE speedup", "FIRE steps"], srows)
    if sc:
        bt = min(sc, key=lambda x: sc[x][1].mean)
        V["scaling_best_threads"] = str(bt)
        V["scaling_best_fire_speedup"] = f(base_f.mean / sc[bt][1].mean, 1)
        be = min(sc, key=lambda x: sc[x][0].mean)
        V["scaling_best_euler_threads"] = str(be)
        V["scaling_best_euler_speedup"] = f(base_e.mean / sc[be][0].mean, 1)
        V["fire8"] = f(sc[8][1].mean, 3) if 8 in sc else "n/a"
        V["fire16"] = f(sc[16][1].mean, 3) if 16 in sc else "n/a"
        V["fire32"] = f(sc[32][1].mean, 3) if 32 in sc else "n/a"
        V["euler_1t"] = f(base_e.mean, 4)
        V["euler_best"] = f(sc[be][0].mean, 4)

    # -- 5 memory and start-up
    mem = load(res, "memory")
    lud = load(res, "ludwig")
    def mb(a): return f(statistics.mean(a.rss) / 1024, 0) if a.rss else "n/a"
    def wl(a): return f(statistics.mean(a.wall), 2) if a.wall else "n/a"
    v_cpu_m = Agg(sel(mem, code="volterra", device="cpu"))
    v_gpu_m = Agg(sel(mem, code="volterra", device="gpu"))
    o_cpu_m = Agg(sel(mem, code="openqmin", device="cpu"))
    o_gpu_m = Agg(sel(mem, code="openqmin", device="gpu"))
    l32 = Agg(sel(lud, code="ludwig", threads="32"))
    l1 = Agg(sel(lud, code="ludwig", threads="1"))
    base = statistics.mean(v_cpu_m.rss) if v_cpu_m.rss else float("nan")
    def rel(a):
        return f(statistics.mean(a.rss) / base, 1) + "x" if a.rss and base == base else "n/a"
    T["memory"] = md_table(["Code", "Configuration", "Peak RSS (MB)", "Relative to volterra CPU", "Process wall-clock (s)"], [
        ["volterra", "CPU FIRE", mb(v_cpu_m), rel(v_cpu_m), wl(v_cpu_m)],
        ["volterra", "GPU FIRE (host RSS)", mb(v_gpu_m), rel(v_gpu_m), wl(v_gpu_m)],
        ["open-Qmin", "CPU, 1 rank", mb(o_cpu_m), rel(o_cpu_m), wl(o_cpu_m)],
        ["open-Qmin", "GPU (host RSS)", mb(o_gpu_m), rel(o_gpu_m), wl(o_gpu_m)],
        ["Ludwig", "CPU, 32 threads, lattice Boltzmann", mb(l32), rel(l32), wl(l32)],
    ], ["l", "l", "r", "r", "r"])
    V["rss_v"] = mb(v_cpu_m); V["rss_oc"] = mb(o_cpu_m); V["rss_og"] = mb(o_gpu_m); V["rss_l"] = mb(l32); V["rss_vg"] = mb(v_gpu_m)
    V["rss_oc_ratio"] = rel(o_cpu_m); V["rss_l_ratio"] = rel(l32)
    st = load(res, "startup")
    ctx = [float(r["ctx_s"]) for r in st]
    o_gpu_rep = Agg(sel(mem, code="openqmin", device="gpu"))
    o_cpu_rep = Agg(sel(mem, code="openqmin", device="cpu"))
    start_rows = [
        ["volterra GPU", "CUDA context and module load", f(statistics.mean(ctx), 2) if ctx else "n/a", f(min(ctx), 2) if ctx else "", f(max(ctx), 2) if ctx else ""],
    ]
    if o_gpu_rep.wall and o_gpu_rep.vals:
        d = [w - t_ for w, t_ in zip(o_gpu_rep.wall, o_gpu_rep.vals)]
        start_rows.append(["open-Qmin GPU", "process wall-clock minus reported time", f(statistics.mean(d), 2), f(min(d), 2), f(max(d), 2)])
    if o_cpu_rep.wall and o_cpu_rep.vals:
        d = [w - t_ for w, t_ in zip(o_cpu_rep.wall, o_cpu_rep.vals)]
        start_rows.append(["open-Qmin CPU", "process wall-clock minus reported time", f(statistics.mean(d), 2), f(min(d), 2), f(max(d), 2)])
    T["startup"] = md_table(["Code", "Quantity", "Mean (s)", "Min (s)", "Max (s)"], start_rows, ["l", "l", "r", "r", "r"])
    V["ctx_mean"] = f(statistics.mean(ctx), 2) if ctx else "n/a"
    V["ctx_min"] = f(min(ctx), 2) if ctx else "n/a"; V["ctx_max"] = f(max(ctx), 2) if ctx else "n/a"
    if o_gpu_rep.wall and o_gpu_rep.vals:
        V["oq_gpu_startup"] = f(statistics.mean([w - t_ for w, t_ in zip(o_gpu_rep.wall, o_gpu_rep.vals)]), 1)
    if o_cpu_rep.wall and o_cpu_rep.vals:
        V["oq_cpu_startup"] = f(statistics.mean([w - t_ for w, t_ in zip(o_cpu_rep.wall, o_cpu_rep.vals)]), 1)

    # -- 6 convergence
    c = load(res, "convergence")
    crows = []
    conv = {}
    for tgt in ("1e-3", "1e-4"):
        for code, dev, preset, label, cfg in [
            ("openqmin", "cpu", "defaults", "open-Qmin", "CPU, 1 rank"),
            ("openqmin", "gpu", "defaults", "open-Qmin", "GPU"),
            ("volterra", "cpu", "defaults", "volterra", "CPU FIRE, open-Qmin constants"),
            ("volterra", "cpu", "tuned", "volterra", "CPU FIRE, `matched_tuned`"),
        ]:
            rows_ = sel(c, code=code, device=dev, preset=preset, target=tgt)
            if code == "volterra":
                rows_ = [r for r in rows_ if r["kind"] == "fire"]
            a = Agg(rows_)
            conv[(code, dev, preset, tgt)] = a
            crows.append([tgt, label, cfg, a.steps_s, f(a.mean, 3) if a.n else "not measured", a.n])
    eu = Agg(sel(c, code="volterra", kind="euler"))
    crows.append(["1e-3", "volterra", "CPU Euler, `dt=0.0005`", eu.steps_s, f(eu.mean, 3) if eu.n else "not measured", eu.n])
    T["convergence"] = md_table(["Target", "Code", "Configuration", "Steps", "Mean (s)", "Repeats"], crows, ["l", "l", "l", "r", "r", "r"])
    V["euler_steps"] = eu.steps_s; V["euler_time"] = f(eu.mean, 3)
    V["euler_converged"] = "yes" if eu.n and all(r.get("converged") == "true" for r in sel(c, code="volterra", kind="euler")) else "no"
    a = conv.get(("volterra", "cpu", "tuned", "1e-3")); b = conv.get(("volterra", "cpu", "defaults", "1e-3"))
    V["conv_tuned_steps"] = a.steps_s if a else "n/a"; V["conv_def_steps"] = b.steps_s if b else "n/a"
    oc3 = conv.get(("openqmin", "cpu", "defaults", "1e-3")); oc4 = conv.get(("openqmin", "cpu", "defaults", "1e-4"))
    V["oq50_steps_3"] = oc3.steps_s if oc3 else "n/a"; V["oq50_steps_4"] = oc4.steps_s if oc4 else "n/a"
    og3 = conv.get(("openqmin", "gpu", "defaults", "1e-3")); og4 = conv.get(("openqmin", "gpu", "defaults", "1e-4"))
    V["oq50g_steps_3"] = og3.steps_s if og3 else "n/a"; V["oq50g_steps_4"] = og4.steps_s if og4 else "n/a"
    V["oq50_t_3"] = f(oc3.mean, 3) if oc3 else "n/a"; V["oq50_t_4"] = f(oc4.mean, 3) if oc4 else "n/a"
    V["euler_vs_fire"] = f(eu.mean / a.mean, 1) if a and a.n and eu.n else "n/a"

    # -- 7 braid
    br = load(res, "braid")
    brows, full = [], []
    bag = {}
    for pth in ("native", "pyo3", "python"):
        for cfg in ("golden", "silver"):
            rows_ = [r for r in br if r["path"] == pth and r["config"] == cfg]
            ns_ = [float(r["ns_site"]) for r in rows_]
            dm = [float(r["det_ms"]) for r in rows_]
            wm = [float(r["word_ms"]) for r in rows_ if r.get("word_ms")]
            bag[(pth, cfg)] = (statistics.mean(ns_) if ns_ else float("nan"), statistics.mean(dm) if dm else float("nan"),
                               statistics.mean(wm) if wm else float("nan"), len(rows_))
    label = {"native": "volterra, native Rust", "pyo3": "volterra through PyO3", "python": "Python reference (`braid_tracker_v2.py`)"}
    for pth in ("native", "pyo3", "python"):
        g, sv = bag[(pth, "golden")], bag[(pth, "silver")]
        ref = bag[("python", "golden")][0]
        brows.append([label[pth], f(g[0], 1), f(sv[0], 1), f(ref / g[0], 0) + "x" if g[0] == g[0] else "n/a"])
        full.append([label[pth], f"{g[1]:.2f}", f"{g[2]:.3f}", f"{sv[1]:.2f}", f"{sv[2]:.3f}"])
    T["braid_detect"] = md_table(["Path", "Golden (ns/site)", "Silver (ns/site)", "Speed-up against Python"], brows)
    T["braid_full"] = md_table(["Path", "Golden detection (ms)", "Golden track and word (ms)", "Silver detection (ms)", "Silver track and word (ms)"], full)
    V["braid_native_x"] = f(bag[("python", "golden")][0] / bag[("native", "golden")][0], 0) if bag[("native", "golden")][0] == bag[("native", "golden")][0] else "n/a"
    V["braid_pyo3_x"] = f(bag[("python", "golden")][0] / bag[("pyo3", "golden")][0], 0) if bag[("pyo3", "golden")][0] == bag[("pyo3", "golden")][0] else "n/a"
    V["braid_native_ns"] = f(bag[("native", "golden")][0], 1)
    V["braid_words_match"] = "yes" if br and all(r.get("words_match", "True") == "True" for r in br if r["path"] in ("pyo3", "python")) else "no"
    V["braid_words_text"] = ("Braid words from the PyO3 path and the Python reference match for both configurations."
                             if V["braid_words_match"] == "yes" else
                             "Braid words from the PyO3 path and the Python reference differ in at least one configuration.")

    # -- 8 ludwig
    lrows = []
    ve = thr.get(100, (None,) * 5)[0] if thr.get(100) else None
    vf = thr.get(100, (None,) * 5)[1] if thr.get(100) else None
    for th, a in ((32, l32), (1, l1)):
        us = Agg(sel(lud, threads=str(th)), "us_site_step")
        lrows.append(["Ludwig (lattice Boltzmann, D3Q19)", f"CPU, {th} thread{'s' if th > 1 else ''}", f(us.mean, 4) if us.vals else "n/a", mb(a)])
    if ve is not None and ve.vals:
        lrows.append(["volterra (fused Euler)", "CPU, all threads", f(ve.mean, 4), "n/a"])
    T["ludwig"] = md_table(["Code", "Configuration", "us/site/step", "Peak RSS (MB)"], lrows, ["l", "l", "r", "r"])
    us32 = Agg(sel(lud, threads="32"), "us_site_step"); us1 = Agg(sel(lud, threads="1"), "us_site_step")
    V["ludwig_us32"] = f(us32.mean, 3) if us32.vals else "n/a"; V["ludwig_us1"] = f(us1.mean, 3) if us1.vals else "n/a"
    if us32.vals and ve is not None and ve.vals:
        V["ludwig_ratio_euler"] = f(us32.mean / ve.mean, 1)
    if us32.vals and vf is not None and vf.vals:
        V["ludwig_ratio_fire"] = f(us32.mean / vf.mean, 1)

    # -- 9 active nematics, tables built by bench/active/report_active.py
    sys.path.insert(0, str(Path(__file__).resolve().parent / "active"))
    import report_active  # noqa: E402

    va, ta = report_active.build(res)
    V.update(va)
    T.update(ta)

    # -- elapsed
    el = res / "elapsed.txt"
    secs = []
    total = ""
    if el.exists():
        for ln in el.read_text().splitlines():
            p = ln.split()
            if len(p) == 2 and p[0] == "total":
                total = p[1]
            elif len(p) == 2 and p[1].isdigit():
                secs.append((p[0], int(p[1])))
    V["total_minutes"] = f(int(total) / 60, 0) if total else "n/a"
    T["elapsed"] = md_table(["Section", "Seconds"], [[a_, b_] for a_, b_ in secs])
    return V, T


def cmd_render(a: argparse.Namespace) -> None:
    res = Path(a.results)
    V, T = build_values(res)
    text = Path(a.template).read_text()
    missing: list[str] = []

    def sub_t(m):
        key = m.group(1)
        if key not in T:
            raise SystemExit(f"template names unknown table {key}")
        return T[key]

    def sub_v(m):
        key = m.group(1)
        if key not in V:
            missing.append(key)
            return "n/a"
        return V[key]

    text = re.sub(r"\{\{table:(\w+)\}\}", sub_t, text)
    text = re.sub(r"\{\{(\w+)\}\}", sub_v, text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if missing:
        print(f"warning: no value for {sorted(set(missing))} (section not run or not measured); written as n/a", file=sys.stderr)
    Path(a.out).write_text(text)
    (res / "values.json").write_text(json.dumps(V, indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
