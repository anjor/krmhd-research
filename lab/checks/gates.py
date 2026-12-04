#!/usr/bin/env python
"""Run gates: does a finished forced KRMHD run pass the four gates every run must pass before any result?

It recomputes each gate from the run's saved time series, not from the values the run recorded, with the gate
functions of paper/phase-velocity-slices/scripts/h1lib.py, the same code the run driver calls:

1. Energy conservation: the time-stepping error of the ideal part of the steps, |sum err| / sum inj over the window,
   below --conservation-tol, for the Alfvenic energy E_A and for the free energy W (forcing and dissipation are
   accounted exactly per step).
2. Energy balance: |<inj> - <diss>| / <inj> below --balance-tol over the window, for E_A and for W.
3. Steady state: std/mean of E_A and of W below --steady-tol over the final --steady-window tau_A
   (tau_A = L_z/v_A = 1).
4. Spectral sanity: the time-averaged Alfvenic E(k_perp) over the complete shells has a slope in (-5, -1); the
   fraction of E_A and of W in shells n >= nmax is below --res-tol; the free energy at m > 3M/4 is below --m-tol;
   and at least half of the hypercollisional dissipation is at m >= M/2.

Limits the PI uses now (CLAUDE.md Critical Rule 2, 2026-12-04): conservation 0.01, balance 0.05, steady state 0.10
over the final 50 tau_A, resolution 1e-3 in k_perp and 0.01 in m. These are the defaults. A study's acceptance.yaml
may set other limits at a check-in. --run-limits takes instead the limits in the run's own config (the `gates:`
block), which for P1 runs holds what the PI approved for them, e.g. steady state 0.15 for the H1 runs.

It reads runs written by paper/phase-velocity-slices/scripts/run_forced_turbulence.py, a folder with
<run ID>.npz and <run ID>.json. It also prints the window means of the regime numbers chi_u and chi_out, without
gating them: a weakly turbulent run passes every gate above (lab/gotchas.md).

Usage, from the repository root:
    uv run python lab/checks/gates.py <run folder> [--conservation-tol 0.01] [--balance-tol 0.05]
        [--steady-tol 0.10] [--steady-window 50] [--res-tol 1e-3] [--m-tol 0.01]
    uv run python lab/checks/gates.py <run folder> --run-limits

Prints PASS or FAIL for each gate and overall, and exits 1 on FAIL. A run shorter than the steady-state window, or
one without forcing, cannot pass.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper" / "phase-velocity-slices" / "scripts"))

import p1lib as P  # noqa: E402  (first: it switches JAX to float64)
import h1lib as H  # noqa: E402
import numpy as np  # noqa: E402

DEFAULTS = dict(conservation_tol=0.01, balance_tol=0.05, steady_tol=0.10, steady_window=50.0,
                res_tol=1.0e-3, m_tol=0.01)
CONFIG_KEYS = dict(conservation_tol="conservation_tol", balance_tol="balance_tol", steady_tol="steady_tol",
                   steady_window="steady_window", res_tol="resolution_tol", m_tol="m_tol")


def load(run_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The run's arrays (<run ID>.npz) and metadata (<run ID>.json); the folder may also hold snapshots."""
    run_id = run_dir.name
    npz, js = run_dir / f"{run_id}.npz", run_dir / f"{run_id}.json"
    if not npz.exists() or not js.exists():
        raise FileNotFoundError(f"{run_dir}: expected {npz.name} and {js.name}")
    with np.load(npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    with open(js) as fh:
        meta = json.load(fh)
    return arrays, meta


def limits(args: argparse.Namespace, meta: dict[str, Any]) -> dict[str, float]:
    """The limits to judge against: the run config's `gates:` block with --run-limits, else the arguments."""
    if args.run_limits:
        gc = meta["config"]["gates"]
        return {k: float(gc[c]) for k, c in CONFIG_KEYS.items()}
    return {k: float(getattr(args, k)) for k in DEFAULTS}


def judge(arrays: dict[str, np.ndarray], meta: dict[str, Any], lim: dict[str, float]) -> list[tuple[str, bool, str]]:
    """Recompute the four gates over the final steady_window tau_A, as run_forced_turbulence.py does."""
    ts = {k[len("ts__"):]: v for k, v in arrays.items() if k.startswith("ts__")}
    T = ts["t"]
    t_start = float(meta["extra"]["t_start"])
    width = lim["steady_window"]
    if T[-1] - t_start < width - 1e-9:
        return [("window", False, f"run covers {T[-1] - t_start:.2f} tau_A < {width} tau_A: no gate can pass")]
    first = int(np.where(H.window_slice(T, width))[0][0])
    sel = np.zeros(len(T), dtype=bool)
    sel[first + 1:] = True                      # interval sums sit on the sample that closes the interval
    Tw = float(ts["acc_sum_dt"][sel].sum())
    injA, injg = float(ts["acc_inj_A"][sel].sum()), float(ts["acc_inj_g"][sel].sum())
    if injA <= 0 or injg <= 0:
        return [("forcing", False, f"injection over the window: E_A {injA:.3g}, W {injg:.3g}; this check is for "
                                   "runs forced in both sectors")]
    lossA = float(ts["acc_loss_A"][sel].sum())
    lossg = float(ts["acc_loss_eta"][sel].sum() + ts["acc_loss_nu"][sel].sum())
    errA, errW = float(ts["acc_err_A"][sel].sum()), float(ts["acc_err_W"][sel].sum())
    dEA = float(ts["E"][-1] - ts["E"][first])
    dW = float(ts["pWm"][-1].sum() - ts["pWm"][first].sum())

    out: list[tuple[str, bool, str]] = []
    cA = H.gate_budget_closure("E_A", errA, injA, lim["conservation_tol"])
    cW = H.gate_budget_closure("W", errW, injg, lim["conservation_tol"])
    out.append(("energy conservation", cA["pass"] and cW["pass"],
                f"time-stepping error / injected: E_A {cA['rel_error']:.2e}, W {cW['rel_error']:.2e} "
                f"(limit {lim['conservation_tol']})"))
    bA = H.gate_energy_balance("E_A", injA, lossA, dEA, Tw, lim["balance_tol"])
    bW = H.gate_energy_balance("W", injg, lossg, dW, Tw, lim["balance_tol"])
    out.append(("energy balance", bA["pass"] and bW["pass"],
                f"|<inj> - <diss>|/<inj>: E_A {bA['rel_diff']:.4f}, W {bW['rel_diff']:.4f} "
                f"(limit {lim['balance_tol']})"))
    ss = H.gate_steady_state(T, {"E_A": ts["E"], "W": ts["pWm"].sum(1)}, width, lim["steady_tol"], t_first=t_start)
    out.append(("steady state", ss["pass"],
                f"std/mean over t = {ss['window'][0]:.2f}..{ss['window'][1]:.2f}: E_A {ss['E_A_fluct']:.4f}, "
                f"W {ss['W_fluct']:.4f} (limit {lim['steady_tol']})"))
    dtk = ts["acc_sum_dt"]
    EAk = H.time_average(ts["EAk"], dtk, first)
    Wk = H.time_average(ts["Wmk"], dtk, first).sum(1)
    pWm = H.time_average(ts["pWm"], dtk, first)
    Dnu = H.time_average(ts["Dnu"], dtk, first)
    nmax = int(arrays["nmax"])
    sp = H.gate_spectral_sanity(np.arange(len(EAk)), EAk, Wk, nmax, float(EAk[nmax:].sum() / EAk.sum()),
                                float(Wk[nmax:].sum() / max(Wk.sum(), 1e-300)), lim["res_tol"], pWm, Dnu,
                                lim["m_tol"])
    out.append(("spectral sanity", sp["pass"],
                f"E_A slope {sp['slope_EA']:.2f} in (-5, -1); outer shells E_A {sp['outer_frac_A']:.1e}, "
                f"W {sp['outer_frac_g']:.1e} (limit {lim['res_tol']}); W at m > 3M/4 {sp['W_frac_m_gt_3M4']:.1e} "
                f"(limit {lim['m_tol']}); D_nu at m >= M/2 {sp['Dnu_frac_m_ge_M2']:.2f} (> 0.5)"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="run folder, e.g. paper/phase-velocity-slices/data/<run ID>")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    ap.add_argument("--run-limits", action="store_true", help="use the limits in the run's own config")
    args = ap.parse_args()

    arrays, meta = load(args.run)
    lim = limits(args, meta)
    results = judge(arrays, meta, lim)
    print(f"{meta['run_id']}: limits {json.dumps(lim)}")
    for name, ok, text in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {text}")
    extra = meta.get("extra", {})
    if "chi_u_window_mean" in extra:
        print(f"  info  regime, not gated: chi_u {extra['chi_u_window_mean']:.2f}, "
              f"chi_out {extra.get('chi_out_window_mean', float('nan')):.2f} (window means recorded by the run)")
    ok = all(r[1] for r in results)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
