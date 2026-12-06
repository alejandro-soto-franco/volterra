"""Tables and values of the active nematic section of BENCHMARKS.md.

Called from bench/report.py, which merges the returned dictionaries into its
own. Reads results/csv/active_*.csv as written by run_active.py; a missing
file leaves its tables reading "not measured".

House style: British English, no em dashes.
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path


def _load(res: Path, name: str) -> list[dict]:
    p = res / "csv" / f"{name}.csv"
    if not p.exists() or p.stat().st_size == 0:
        return []
    with p.open() as fh:
        return list(csv.DictReader(fh))


def _f(x, d=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if x != x:
        return "n/a"
    return f"{x:.{d}g}" if abs(x) < 1e-2 and x != 0 else f"{x:.{d}f}"


def _table(header, rows, align=None):
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = ["---:" if a == "r" else ":---" for a in align]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _relerr(m, t):
    return abs(float(m) - float(t)) / abs(float(t))


def build(res: Path) -> tuple[dict, dict]:
    V: dict[str, str] = {}
    T: dict[str, str] = {}
    nm = "not measured"

    # -- dispersion
    disp = _load(res, "active_dispersion")
    rows = []
    for r in disp:
        k = float(r["k"])
        rows.append([r["set"], _f(k, 3), _f(1e4 * float(r["theory_volterra"]), 3),
                     _f(1e4 * float(r["volterra"]), 3), _f(1e4 * float(r.get("dedalus", "nan") or "nan"), 3),
                     _f(1e4 * float(r["theory_be_inertia"]), 3), _f(1e4 * float(r["ludwig"]), 3)])
    T["active_dispersion"] = _table(
        ["Set", "k", "volterra model, theory", "volterra", "Dedalus (volterra model)",
         "Beris–Edwards with inertia, theory", "Ludwig"], rows) if rows else nm
    # Summary: worst relative error over modes whose rate is not near zero.
    summ = []
    for setname in dict.fromkeys(r["set"] for r in disp):
        rs = [r for r in disp if r["set"] == setname]
        big = lambda r, key: abs(float(r[key])) > 2e-5  # noqa: E731
        def worst(code, th, rs=rs):
            v = [_relerr(r[code], r[th]) for r in rs if big(r, th) and r.get(code) not in ("", None)]
            return max(v) if v else float("nan")
        def med(code, th, rs=rs):
            v = [_relerr(r[code], r[th]) for r in rs if big(r, th) and r.get(code) not in ("", None)]
            return statistics.median(v) if v else float("nan")
        row = [setname,
               _pct(med("volterra", "theory_volterra_discrete")), _pct(worst("volterra", "theory_volterra_discrete")),
               _pct(med("volterra", "theory_volterra")), _pct(worst("volterra", "theory_volterra")),
               _pct(med("dedalus", "theory_volterra")) if rs and "dedalus" in rs[0] else "n/a",
               _pct(med("ludwig", "theory_be_inertia")), _pct(worst("ludwig", "theory_be_inertia")),
               _pct(med("theory_volterra", "theory_be_stokes"))]
        summ.append(row)
        V[f"disp_{setname}_v_med"] = row[3]
        V[f"disp_{setname}_v_worst"] = row[4]
        V[f"disp_{setname}_vd_med"] = row[1]
        V[f"disp_{setname}_dedalus_med"] = row[5]
        V[f"disp_{setname}_l_med"] = row[6]
        V[f"disp_{setname}_l_worst"] = row[7]
        V[f"disp_{setname}_model_gap"] = row[8]
    T["active_dispersion_summary"] = _table(
        ["Set", "volterra against its discrete theory, median", "worst",
         "volterra against continuum theory, median", "worst", "Dedalus against continuum theory, median",
         "Ludwig against Beris–Edwards with inertia, median", "worst",
         "volterra model against Beris–Edwards (theory), median"], summ) if summ else nm

    # -- fields
    fld = _load(res, "active_fields")
    rows = []
    for r in fld:
        rows.append([r["set"], r["code"], r["n"], _f(r["dx"], 3), r["against"], _f(r["err_dq"], 3),
                     _f(r.get("order_dq", ""), 2), _f(r["err_u"], 3), _f(r.get("order_u", ""), 2)])
    T["active_fields"] = _table(["Set", "Code", "n", "dx", "Reference", "Rel. L2 error of Q(T) - Q(0)",
                                 "Order", "Rel. L2 error of u(T)", "Order"], rows,
                                ["l", "l", "r", "r", "l", "r", "r", "r", "r"]) if rows else nm
    for r in fld:
        V[f"fld_{r['set']}_{r['code']}_{r['n']}_dq"] = _f(r["err_dq"], 3)
        V[f"fld_{r['set']}_{r['code']}_{r['n']}_u"] = _f(r["err_u"], 3)
        if r.get("order_dq"):
            V[f"fld_{r['set']}_{r['code']}_{r['n']}_order"] = _f(r["order_dq"], 2)

    # -- turbulence
    tb = _load(res, "active_turbulence")
    rows = []
    keys = [("line_density", "Line length per volume", 4), ("u_rms", "rms speed", 4),
            ("ell_q", "Q correlation length", 3), ("ell_u", "u correlation length", 3),
            ("k_centroid", "Spectral centroid of E(k)", 3), ("mean_s", "Mean S", 3)]
    agg = {}
    for grid in dict.fromkeys(r["grid"] for r in tb):
        for code in dict.fromkeys(r["code"] for r in tb):
            rs = [r for r in tb if r["code"] == code and r["grid"] == grid]
            if not rs:
                continue
            agg[(code, grid)] = {}
            for key, _, d in keys:
                vals = [float(r[key]) for r in rs]
                ses = [float(r[key + "_se"]) for r in rs if r[key + "_se"] not in ("", "nan")]
                # Mean of the seed means. The error bar is the larger of the spread
                # between seeds and the combined block-average errors within runs.
                m = statistics.mean(vals)
                se_seed = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else float("nan")
                se_blk = math.sqrt(sum(x * x for x in ses)) / len(ses) if ses else float("nan")
                cand = [x for x in (se_seed, se_blk) if x == x]
                agg[(code, grid)][key] = (m, max(cand) if cand else float("nan"))
    cols = list(agg)
    for key, label, d in keys:
        row = [label]
        for c in cols:
            m, se = agg[c][key]
            row.append(f"{m:.{d}g} ± {se:.1g}" if se == se else f"{m:.{d}g}")
        for grid in dict.fromkeys(g for _, g in cols):
            if ("volterra", grid) in agg and ("ludwig", grid) in agg:
                mv, sv = agg[("volterra", grid)][key]
                ml, sl = agg[("ludwig", grid)][key]
                comb = math.hypot(sv / ml, mv * sl / ml**2) if sv == sv and sl == sl else float("nan")
                row.append(f"{(mv / ml - 1) * 100:+.0f}% ± {100 * comb:.0f}%")
                V[f"turb_{key}_diff_{grid.replace('^3', '')}"] = f"{(mv / ml - 1) * 100:+.0f}"
        rows.append(row)
    grids = list(dict.fromkeys(g for _, g in cols))
    T["active_turbulence"] = _table(
        ["Statistic"] + [f"{c} {g}" for c, g in cols]
        + [f"volterra against Ludwig, {g}" for g in grids if ("volterra", g) in agg and ("ludwig", g) in agg],
        rows) if rows else nm
    for (code, grid), d_ in agg.items():
        for key, _, d in keys:
            V[f"turb_{code}_{grid.replace('^3', '')}_{key}"] = f"{d_[key][0]:.{d}g}"

    # -- cost
    cost = [r for name in ("active_cost", "active_cost_dispersion", "active_cost_fields", "active_cost_turbulence")
            for r in _load(res, name)]
    groups: dict = {}
    for r in cost:
        groups.setdefault((r["part"], r["code"], r["grid"], r.get("note", "")), []).append(r)
    rows = []
    for (part, code, grid, note), rs in groups.items():
        ms = statistics.mean(1e3 * float(r["s_per_time_unit"]) for r in rs)
        runs = f"mean of {len(rs)} runs" if len(rs) > 1 else ""
        rows.append([part, code, grid, _f(rs[0]["dt"], 3), rs[0]["threads"], _f(ms, 3),
                     "; ".join(x for x in (note, runs) if x)])
        V[f"cost_{part}_{code}_{grid.replace('^3', '').replace('x', '_')}"] = _f(ms, 3)
    T["active_cost"] = _table(["Part", "Code", "Grid", "dt", "Threads", "ms per time unit", "Note"], rows,
                              ["l", "l", "l", "r", "r", "r", "l"]) if rows else nm
    el = res / "elapsed.txt"
    V["active_minutes"] = "n/a"
    if el.exists():
        for ln in el.read_text().splitlines():
            p_ = ln.split()
            if len(p_) == 2 and p_[0] == "active" and p_[1].isdigit():
                V["active_minutes"] = f"{int(p_[1]) / 60:.0f}"
    return V, T


def _pct(x):
    if x != x:
        return "n/a"
    if x == 0:
        return "under 1e-5"
    return f"{100 * x:.2g}%"
