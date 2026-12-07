"""Gates of a forcing-off tail (acceptance.yaml), read as for the 64^3 tails (journal, 5 December, entry headed 23:10):
lab/checks/gates.py's own judgment over the whole tail, with the two readings a tail needs because its density forcing
is off and g_0 decays by design:
  - W conservation: the time-stepping error of W against W's loss (hyper-resistive plus hypercollisional) over the
    tail, since the injection into W is zero (energy_conservation.tail_W_denominator: loss, check-in of 7 December (2));
    limit energy_conservation (0.01);
  - W balance: not gated, |<inj> - <diss>|/<inj> has no injection to divide by; the W budget closes through the
    conservation reading above;
  - steady state: not gated (applies_to: forced runs, check-in of 6 December);
  - E_A balance: reported, not gated (applies_to: forced runs, check-in of 7 December): over a tail it measures the
    change of the flow's stored energy, and the conservation reading closes the budget with that storage term;
  - Hermite resolution (W at m > 3M/4 below hermite_resolution's limit): judged at the tail's start state, its first
    sample, when hermite_resolution.tail_reading is "start" (check-in of 7 December): over a tail the fraction rises by
    design as the young, low-m free energy decays first. The whole-tail value is reported.
E_A conservation and the rest of spectral sanity are gates.py's, unchanged.
Usage (from the repository root):
    uv run python studies/05-drain-time/code/tail_gates.py <run folder> [<run folder> ...]
Prints PASS or FAIL per gate and per run, and exits 1 when any run fails.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("gates", ROOT / "lab/checks/gates.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)
ACC = yaml.safe_load((ROOT / "studies/05-drain-time/acceptance.yaml").read_text())["gates"]


def judge_tail(run_dir: Path) -> list[tuple[str, bool, str]]:
    """The gates of one tail, over its whole length (the window is the tail)."""
    arrays, meta = G.load(run_dir)
    ts = {k[len("ts__"):]: v for k, v in arrays.items() if k.startswith("ts__")}
    T = ts["t"]
    width = float(T[-1] - float(meta["extra"]["t_start"]))
    lim = dict(conservation_tol=ACC["energy_conservation"]["limit"], balance_tol=ACC["energy_balance"]["limit"],
               steady_tol=1.0, steady_window=width, res_tol=ACC["kperp_resolution"]["limit"],
               m_tol=ACC["hermite_resolution"]["limit"])
    at_start = ACC["hermite_resolution"].get("tail_reading") == "start"
    if at_start:
        lim["m_tol"] = float("inf")       # spectral sanity without its m-resolution part, judged at the start below
    # gates.py's judge() stops when a sector has no injection, so the spectral gate is judged on a copy whose
    # W injection is replaced by W's loss; the W budget gates it would print are not read.
    sel = np.zeros(len(T), dtype=bool)
    sel[1:] = True
    lossg = float(ts["acc_loss_eta"][sel].sum() + ts["acc_loss_nu"][sel].sum())
    proxy = dict(arrays)
    per_step = (ts["acc_loss_eta"].reshape(len(T), -1).sum(1) + ts["acc_loss_nu"].reshape(len(T), -1).sum(1))
    proxy["ts__acc_inj_g"] = np.where(sel, per_step, 0.0).reshape(ts["acc_inj_g"].shape)
    out = {name: (ok, msg) for name, ok, msg in G.judge(proxy, meta, lim)}
    errA, injA = float(ts["acc_err_A"][sel].sum()), float(ts["acc_inj_A"][sel].sum())
    lossA = float(ts["acc_loss_A"][sel].sum())
    errW = float(ts["acc_err_W"][sel].sum())
    if ACC["energy_conservation"].get("tail_W_denominator") != "loss":
        raise SystemExit("acceptance.yaml: energy_conservation.tail_W_denominator is not 'loss'; this script reads only that term")
    cA, cW = abs(errA) / injA, abs(errW) / lossg
    tol = lim["conservation_tol"]
    res = [("energy conservation", cA < tol and cW < tol,
            f"E_A error / injected {cA:.2e}; W error / W's loss {cW:.2e} (limit {tol})")]
    bA = G.H.gate_energy_balance("E_A", injA, lossA, float(ts["E"][-1] - ts["E"][0]),
                                 float(ts["acc_sum_dt"][sel].sum()), lim["balance_tol"])
    if ACC["energy_balance"].get("applies_to") == "forced runs":
        print(f"  info  E_A balance, not gated on a tail: {bA['rel_diff']:.4f}")
    else:
        res.append(("energy balance (E_A)", bA["pass"], f"E_A {bA['rel_diff']:.4f} (limit {lim['balance_tol']})"))
    res.append(("spectral sanity", *out["spectral sanity"]))
    if at_start:
        pW = ts["pWm"]
        M = pW.shape[1] - 1
        f0 = float(pW[0, 3 * M // 4 + 1:].sum() / pW[0].sum())
        dtk = ts["acc_sum_dt"][1:]
        pWt = (pW[1:] * dtk[:, None]).sum(0) / dtk.sum()
        ft = float(pWt[3 * M // 4 + 1:].sum() / pWt.sum())
        m_lim = ACC["hermite_resolution"]["limit"]
        res.append(("Hermite resolution at the start state", f0 < m_lim,
                    f"W at m > 3M/4 {f0:.1e} (limit {m_lim}); over the tail {ft:.1e}, not gated"))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    bad = 0
    for r in ap.parse_args().runs:
        res = judge_tail(Path(r))
        ok = all(p for _, p, _ in res)
        bad += not ok
        print(f"{Path(r).name}: {'PASS' if ok else 'FAIL'}")
        for name, p, msg in res:
            print(f"  {'PASS' if p else 'FAIL'}  {name}: {msg}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
