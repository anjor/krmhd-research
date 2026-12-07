#!/usr/bin/env python
"""Sources for numbers printed in the paper without a data source (numbers check of 7 December 2026).

Each printed line starts with <section file>:<line> of the number it checks.  Every quantity is dimensionless unless a
unit is given; times are in tau_A = L_z/v_A = 1 (configs/forced_beta1.yaml, units line: v_A = 1, L = 1).

05-frozen:89, the k_z-only prediction against GANDALF (figure fig:frozen a; runs of configs/frozen_line.yaml).
  W(m) = p_m <g_m^2> at t = 0.125 of the run at N = 64, as figure fig:frozen (a) draws it (fig_frozen.py):
  W = GANDALF (NL__pW_m), W_kz = the k_z-only prediction (LZ__pW_m), W_fr = frozen-line prediction (FR__pW_m).
  * the factor W(m)/W_kz(m) at m = 8 (and at every N, and its inverse);
  * the norm sum_m |W - W_kz| / sum_m W_kz (fig_frozen.json nl_vs_lz."0.125"."64".W, the 15%), and the share of
    that norm carried by m <= 2, taken two ways: the share of the numerator sum_m |W - W_kz| and the share of the
    denominator sum_m W_kz.  The free energy is conserved by both the ideal run and the k_z-only problem, so
    sum_m (W - W_kz) = 0 and the numerator splits into two equal halves of opposite sign.
07-simulations:103, W(35) in the run at beta_i = 0.05, chi = 0.96 (P1_forced-beta0p05-m128_20261110_110114).
  W(35) = p_35 <g_35^2> (ts__pWm) at the sample nearest each of the eight field-line snapshot times
  (fieldlines_snap_*.npz "t", the pairing of h1_noecho.py), divided by its window mean (trapezoidal time average,
  h1lib.time_average, over the window of h1_pilot.py: the final steady_window of the run, or the window of
  configs/h1_acceptance.yaml).  Also the no-echo ratio Pi_{m+1/2}/(s c_m kappa_1(m) W(m)) at m = 35 with Pi and W
  averaged over the window (h1_analysis.json no_echo.Pi_fa_over_noecho) and paired at the snapshot times
  (h1_noecho.json b005.paired, recomputed here as h1_noecho.py does).
D-methods:9, the settling of the total free energy W = sum_m p_m <g_m^2> (ts__pWm summed over m) in the run at
  beta_i = 1, 64^3, M = 32 (P1_forced-beta1_20261015_122613), which starts from G = 0 at t = 0.  Run length, window,
  window mean of W (trapezoidal), its std/mean (dt-weighted as h1_pilot.py), and the first time at which W reaches
  1, 0.95 and 0.90 of the window mean and mean - std; the time after which W never again falls below the window's
  minimum, and below mean - 2 std.
D-methods:53 (now :66), footnotes a and e of table tab:checks: the block spreads at each m.  The window of h1_pilot.py is cut into the
  four blocks of h1lib.block_averages; each average (W(m), Pi_{m+1/2}, D_perp(m), D_nu(m), all divided by the block's
  injection rate, and the collisional share) gets the spread (max - min)/|mean| over the blocks (h1lib.rel_spread),
  over the ranges of the block check in h1_pilot.apply_gate_decisions (m <= 3M/4; m + 1/2 <= 3M/4; m <= 3M/4;
  m >= M/2).  Runs of footnote a: beta_i = 1, 64^3, M = 64; beta_i = 0.3, 128^3; beta_i = 1 with g_1 forced; and,
  for footnote e, beta_i = 0.3, M = 192.  The named spreads are printed, then the largest spread of every other
  average and m, over the gate ranges and, as an alternative, over every m.  footnotes() checks the revised
  footnotes: the spreads that exceed 19% once rounded (>= 0.195) besides the named ones, given as ranges of m with
  their largest value, and the largest spread left after them; for footnote e, D_perp(1) and the rest.

Reads (all saved, local): data/computed/fig_frozen.json and data/P1_frozen-N*/<run>.npz; data/<run>/<run>.npz
(ts__t, ts__acc_sum_dt, ts__pWm, ts__Pi_fa, ts__E, ts__acc_inj_g, ts__acc_loss_eta, ts__acc_loss_nu), <run>.json
(config), h1_analysis.json and fieldlines_snap_*.npz of the forced runs; data/h1_noecho.json; configs/h1_acceptance.yaml.
Writes nothing.

Usage (from the repository root):
    uv run python paper/phase-velocity-slices/analysis/h1_unsourced_numbers.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import p1lib as P  # noqa: E402
import h1lib as H  # noqa: E402
from h1_block_spreads import RUNS  # noqa: E402

T_FIG = 0.125        # output time of panel (a) of fig:frozen (fig_frozen.py t_fig)
M_W35 = 35           # the moment of the 0.85 (h1_noecho.json b005.argmin_8_M2)


def load_run(run_id: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Time series (ts__ arrays, prefix stripped) and metadata of one forced run."""
    rd = P.DATA / run_id
    with np.load(rd / f"{run_id}.npz") as z:
        ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__") and k != "ts__C_slice"}
    return ts, json.load(open(rd / f"{run_id}.json"))


def window_first(ts: dict[str, np.ndarray], meta: dict[str, Any], acc: dict[str, Any]) -> int:
    """Index of the first sample of the averaging window, as h1_pilot.py and h1_block_spreads.py choose it."""
    run_acc = (acc.get("runs") or {}).get(meta["run_id"], {})
    width = float(run_acc.get("window", meta["config"]["gates"]["steady_window"]))
    t = ts["t"]
    win = H.window_slice(t, width) if t[-1] - t[0] >= width else np.ones_like(t, dtype=bool)
    return int(np.where(win)[0][0])


# ------------------------------------------------------------------------------------------------------------------
def frozen() -> None:
    """05-frozen:89: W/W_kz at m = 8 and the share of the k_z-only norm carried by m <= 2."""
    fj = json.load(open(P.DATA / "computed" / "fig_frozen.json"))
    stored = float(fj["nl_vs_lz"][str(T_FIG)]["64"]["W"])
    for N, rid in sorted(fj["runs"].items(), key=lambda kv: int(kv[0])):
        with np.load(P.DATA / rid / f"{rid}.npz") as z:
            i = int(np.argmin(np.abs(z["t_out"] - T_FIG)))
            W, Wkz = z["NL__pW_m"][i], z["LZ__pW_m"][i]
        if N != "64":
            print(f"05-frozen:89 W/W_kz at m=8, N={N}, t={T_FIG}: {W[8] / Wkz[8]:.2f}")
            continue
        rid64, W64, Wkz64 = rid, W, Wkz
    W, Wkz, rid = W64, Wkz64, rid64
    d = np.abs(W - Wkz)
    print(f"05-frozen:89 run {rid}, t = {T_FIG}, M = {len(W) - 1}")
    print("05-frozen:89 W/W_kz for m = 0..8: " + " ".join(f"{x:.3f}" for x in W / Wkz))
    print("05-frozen:89 |W - W_kz|/W_kz for m = 0..8: " + " ".join(f"{x:.3f}" for x in d / Wkz))
    print(f"05-frozen:89 miss factor W/W_kz at m=8 (N=64, the figure's run): {W[8] / Wkz[8]:.1f} "
          f"(inverse W_kz/W {Wkz[8] / W[8]:.4f}); next largest, at m=7: {W[7] / Wkz[7]:.2f}")
    print(f"05-frozen:89 norm sum|W-W_kz|/sum W_kz: {d.sum() / Wkz.sum():.4f} (fig_frozen.json "
          f"nl_vs_lz.\"{T_FIG}\".\"64\".W = {stored:.4f})")
    print(f"05-frozen:89 sum(W - W_kz)/sum W_kz (free energy conserved by both): {(W - Wkz).sum() / Wkz.sum():.1e}")
    print(f"05-frozen:89 share of the numerator sum|W-W_kz| carried by m<=2: {d[:3].sum() / d.sum():.4f}")
    print(f"05-frozen:89 share of the denominator sum W_kz carried by m<=2: {Wkz[:3].sum() / Wkz.sum():.4f}")
    print(f"05-frozen:89 share of sum W (GANDALF) carried by m<=2: {W[:3].sum() / W.sum():.4f}")


# ------------------------------------------------------------------------------------------------------------------
def w35(acc: dict[str, Any]) -> None:
    """07-simulations:103: W(35) at the eight snapshot times over its window mean, and the paired ratio at m = 35."""
    rid = RUNS["b005"]
    ts, meta = load_run(rid)
    first = window_first(ts, meta, acc)
    t, W = ts["t"], ts["pWm"]
    mean35 = float(H.time_average(W[:, M_W35], ts["acc_sum_dt"], first))
    snaps = [np.load(f) for f in sorted((P.DATA / rid).glob("fieldlines_snap_*.npz"))]
    idx = [int(np.argmin(np.abs(t - float(z["t"])))) for z in snaps]
    r = np.array([W[i, M_W35] / mean35 for i in idx])
    print(f"07-simulations:103 run {rid}, window t = {t[first]:.2f}..{t[-1]:.2f}, {len(snaps)} snapshots at t = "
          + " ".join(f"{t[i]:.1f}" for i in idx))
    print(f"07-simulations:103 W(35)(t_s)/window mean at the snapshots: " + " ".join(f"{x:.3f}" for x in r))
    print(f"07-simulations:103 W(35) range over the snapshots / window mean: {r.min():.2f} to {r.max():.2f} "
          f"(mean of the eight {r.mean():.3f})")
    an = json.load(open(P.DATA / rid / "h1_analysis.json"))
    cfg = meta["config"]
    s = math.sqrt(P.parse_number(cfg["velocity"]["beta_i"]))
    c_m = np.array(an["no_echo"]["coefficient_c_m"], dtype=float)
    num = sum(ts["Pi_fa"][i] for i in idx)
    den = sum(s * c_m * z["kappa1_m_par"][:-1] * W[i][:-1] for i, z in zip(idx, snaps))
    stored = json.load(open(P.DATA / "h1_noecho.json"))["b005"]
    print(f"07-simulations:103 no-echo ratio at m=35, window means: {an['no_echo']['Pi_fa_over_noecho'][M_W35]:.3f}; "
          f"paired at the snapshot times: {num[M_W35] / den[M_W35]:.3f} (h1_noecho.json b005.paired[35] = "
          f"{stored['paired'][M_W35]:.3f})")


# ------------------------------------------------------------------------------------------------------------------
def settle(acc: dict[str, Any]) -> None:
    """D-methods:9: when the total free energy of the beta_i = 1, M = 32 run reaches its window mean."""
    rid = RUNS["b1"]
    ts, meta = load_run(rid)
    first = window_first(ts, meta, acc)
    t, dts = ts["t"], ts["acc_sum_dt"]
    Wt = ts["pWm"].sum(1)
    mean = float(H.time_average(Wt, dts, first))
    w = dts[first + 1:]
    mu = np.average(Wt[first + 1:], weights=w)
    std = float(np.sqrt(np.average((Wt[first + 1:] - mu) ** 2, weights=w)))
    wmin = float(Wt[first:].min())

    def first_at(level: float) -> float:
        return float(t[np.argmax(Wt >= level)])

    def stays_above(level: float) -> float:
        below = np.where(Wt < level)[0]
        return float(t[below[-1] + 1]) if len(below) else float(t[0])

    print(f"D-methods:9 run {rid}: t = {t[0]:.2f}..{t[-1]:.2f} tau_A (length {t[-1] - t[0]:.2f}); window "
          f"t = {t[first]:.3f}..{t[-1]:.2f} ({t[-1] - t[first]:.2f} tau_A); W(t=0) = {Wt[0]:.3g}")
    print(f"D-methods:9 window mean of W {mean:.4f}, std/mean {std / mu:.3f}, window min {wmin:.4f} "
          f"({wmin / mean:.3f} of the mean)")
    for f in (1.0, 0.95, 0.90):
        print(f"D-methods:9 first time W reaches {f:.2f} x window mean: {first_at(f * mean):.2f} tau_A")
    print(f"D-methods:9 first time W reaches mean - std ({(mean - std) / mean:.3f} x mean): "
          f"{first_at(mean - std):.2f} tau_A")
    print(f"D-methods:9 time after which W stays above the window minimum: {stays_above(wmin):.2f} tau_A; "
          f"above mean - 2 std: {stays_above(mean - 2 * std):.2f} tau_A")


# ------------------------------------------------------------------------------------------------------------------
CHECKS = ("W", "Pi", "D_perp", "D_nu")


def spreads(run_id: str, acc: dict[str, Any]) -> dict[str, Any]:
    """Block spread at each m of each average of the block check (h1_pilot.apply_gate_decisions), over all m, with
    the gate's range of m, and the run's stored gate record for comparison."""
    ts, meta = load_run(run_id)
    M = int(meta["config"]["velocity"]["M"])
    first = window_first(ts, meta, acc)
    b = H.block_averages(ts["t"], ts["acc_sum_dt"], first, int(acc["steady_state"]["n_blocks"]),
                         dict(W=ts["pWm"], Pi=ts["Pi_fa"]),
                         dict(eps=ts["acc_inj_g"], D_perp=ts["acc_loss_eta"], D_nu=ts["acc_loss_nu"]))
    eps = np.asarray(b["eps"], dtype=float)[:, None]
    sp = {k: H.rel_spread(np.asarray(b[k], dtype=float) / eps) for k in CHECKS}
    share = b["D_nu"].sum(1) / (b["D_nu"].sum(1) + b["D_perp"].sum(1))
    gate = dict(W=np.arange(M + 1) <= 3 * M // 4, Pi=np.arange(M) <= 3 * M // 4 - 1,
                D_perp=np.arange(M + 1) <= 3 * M // 4, D_nu=np.arange(M + 1) >= M // 2)
    an = json.load(open(P.DATA / run_id / "h1_analysis.json"))["gates_applied"]["gates"]["steady_state"]["blocks"]
    stored = {"W": an["W(m), m <= 3M/4"], "Pi": an["Pi_fa, m+1/2 <= 3M/4"], "D_perp": an["D_perp(m), m <= 3M/4"],
              "D_nu": an["D_nu(m), m >= M/2"]}
    return dict(M=M, sp=sp, gate=gate, share=float(H.rel_spread(share)), stored=stored,
                stored_share=an["collisional share of the dissipation"]["max_spread"])


def block_spreads(acc: dict[str, Any]) -> None:
    """D-methods:53 footnote a (and e): named spreads, and the largest of every other average and m."""
    runs = dict(b1_M64="beta 1, 64^3, M 64", b03_N128="beta 0.3, 128^3", b1_mf1="beta 1, g_1 forced",
                b03_M192="beta 0.3, M 192 (footnote e)")
    named = {"b1_M64": [("D_perp", 0), ("D_perp", 1)], "b03_N128": [("D_perp", 0)],
             "b1_mf1": [("D_perp", 1), ("W", 1)], "b03_M192": [("D_perp", 0)]}
    S = {lab: spreads(RUNS[lab], acc) for lab in runs}
    for lab, d in S.items():
        dev = max(max(abs(float(d["sp"][k][d["gate"][k]].max()) - d["stored"][k]["max_spread"]) for k in CHECKS),
                  abs(d["share"] - d["stored_share"]))
        print(f"D-methods:53 {lab} ({runs[lab]}, {RUNS[lab]}): gate maxima reproduce h1_analysis.json to {dev:.1e}; "
              + ", ".join(f"{k} max {d['sp'][k][d['gate'][k]].max():.3f} at m={int(np.flatnonzero(d['gate'][k])[d['sp'][k][d['gate'][k]].argmax()])}"
                          for k in CHECKS) + f", collisional share {d['share']:.3f}")
    for lab, items in named.items():
        for k, m in items:
            print(f"D-methods:53 named: {k}({m}) block spread, {lab}: {S[lab]['sp'][k][m]:.3f}")
    for lab in ("b03_N128", "b1_mf1"):
        print(f"D-methods:53 for comparison: D_perp(1) {lab}: {S[lab]['sp']['D_perp'][1]:.3f}; D_perp(0) {lab}: "
              f"{S[lab]['sp']['D_perp'][0]:.3f}; W(0) {lab}: {S[lab]['sp']['W'][0]:.3f}")

    def others(labs: tuple[str, ...], gate_only: bool) -> list[tuple[float, str, str, int]]:
        rows = []
        for lab in labs:
            d = S[lab]
            for k in CHECKS:
                for m in np.flatnonzero(d["gate"][k] if gate_only else np.ones_like(d["sp"][k], bool)):
                    if (k, int(m)) not in named[lab] and np.isfinite(d["sp"][k][m]):   # D_nu = 0 at m < 2: 0/0
                        rows.append((float(d["sp"][k][m]), lab, k, int(m)))
            rows.append((d["share"], lab, "collisional share", -1))
        return sorted(rows, reverse=True)

    def fmt(rows: list[tuple[float, str, str, int]], n: int) -> str:
        return "; ".join(f"{x:.3f} {lab} {k}" + (f"({m})" if m >= 0 else "") for x, lab, k, m in rows[:n])

    a_runs = ("b1_M64", "b03_N128", "b1_mf1")
    for gate_only, txt in ((True, "gate ranges of m"), (False, "every m, 0..M")):
        rows = others(a_runs, gate_only)
        print(f"D-methods:53 footnote a, largest spread of every other average and m ({txt}): {rows[0][0]:.3f} "
              f"({rows[0][1]} {rows[0][2]}({rows[0][3]})); next: {fmt(rows[1:], 4)}")
        for lab in a_runs:
            r = others((lab,), gate_only)
            over = [f"{k}({m})" for x, _, k, m in r if x >= 0.195]
            print(f"D-methods:53   {lab}, other averages ({txt}): {fmt(r, 3)}; {len(over)} above 0.195"
                  + (f": {' '.join(over)}" if over else ""))
        r = others(("b03_M192",), gate_only)
        over = [f"{k}({m})" for x, _, k, m in r if x >= 0.195]
        print(f"D-methods:53 footnote e (b03_M192), every average but D_perp(0) ({txt}): {fmt(r, 3)}; {len(over)} above "
              f"0.195" + (f": {' '.join(over)}" if over else ""))


def ranges(ms: list[int]) -> str:
    """Consecutive integers as ranges: [1, 2, 3, 4, 11, 12] -> '1-4, 11-12'."""
    out, ms = [], sorted(ms)
    i = 0
    while i < len(ms):
        j = i
        while j + 1 < len(ms) and ms[j + 1] == ms[j] + 1:
            j += 1
        out.append(f"{ms[i]}-{ms[j]}" if j > i else f"{ms[i]}")
        i = j + 1
    return ", ".join(out)


def footnotes(acc: dict[str, Any]) -> None:
    """D-methods tab:checks footnotes a and e as revised: the block spreads (gate ranges of m) that exceed 19% once
    rounded (>= 0.195), other than the ones each footnote names, and the largest spread left after them."""
    named = {"b1_M64": [("D_perp", 0), ("D_perp", 1)], "b03_N128": [("D_perp", 0)],
             "b1_mf1": [("D_perp", 1), ("W", 1)], "b03_M192": [("D_perp", 0)]}
    S = {lab: spreads(RUNS[lab], acc) for lab in named}

    def items(lab: str) -> list[tuple[float, str, int]]:
        d = S[lab]
        out = [(float(d["sp"][k][m]), k, int(m)) for k in CHECKS for m in np.flatnonzero(d["gate"][k])
               if (k, int(m)) not in named[lab] and np.isfinite(d["sp"][k][m])]
        return out + [(d["share"], "collisional share", -1)]

    above = {lab: sorted([(x, k, m) for x, k, m in items(lab) if x >= 0.195], reverse=True) for lab in named}
    for lab in ("b1_M64", "b03_N128", "b1_mf1"):
        kinds = sorted({k for _, k, _ in above[lab]})
        desc = "; ".join(f"{k}(m) at m = {ranges([m for _, kk, m in above[lab] if kk == k])}" for k in kinds) or "none"
        print(f"D-methods:66 footnote a, {lab}: spreads >= 0.195 other than the named: {len(above[lab])} ({desc})")
        if above[lab]:
            top = above[lab][0][0]
            at = sorted(m for x, k, m in above[lab] if round(100 * x, 1) == round(100 * top, 1))
            print(f"D-methods:66 footnote a, {lab}: largest of them {top:.4f} ({above[lab][0][1]}), "
                  f"reached at m = {', '.join(map(str, at))} (equal at 0.1%)")
    rest = sorted([(x, lab, k, m) for lab in ("b1_M64", "b03_N128", "b1_mf1") for x, k, m in items(lab)
                   if x < 0.195], reverse=True)
    x, lab, k, m = rest[0]
    print(f"D-methods:66 footnote a, every other average and m (named and listed excepted): max {x:.4f} "
          f"({lab} {k}({m}))")
    d = S["b03_M192"]
    print(f"D-methods:66 footnote e, b03_M192 D_perp(1): {float(d['sp']['D_perp'][1]):.4f}")
    rest_e = sorted([(x, k, m) for x, k, m in items("b03_M192") if (k, m) != ("D_perp", 1)], reverse=True)
    print(f"D-methods:66 footnote e, every other average (D_perp(0), D_perp(1) excepted): max {rest_e[0][0]:.4f} "
          f"({rest_e[0][1]}({rest_e[0][2]}))")


def main() -> int:
    acc = P.load_config("h1_acceptance.yaml")
    frozen()
    w35(acc)
    settle(acc)
    block_spreads(acc)
    footnotes(acc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
