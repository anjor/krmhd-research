"""Second route to <gamma_perp> and r_dir from forcing-off tails (derivations/streaming-tails.md, steps 7 and 9), from
the state alone: it reads no loss accumulator and shares no code with code/stail_sink.py or code/tail_sink.py.

Route W. At each sample the run stores the free energy per Hermite moment, W(m) = p_m <g_m^2> (`pWm`). In a tail
  - the total survival is S(a) = -(1/eps) dW/da (step 7), from the ensemble sum of W = sum_m W(m) differenced over
    0.1 tau_A, at the interval midpoints;
  - the hypercollisional loss is D_nu = sum_m 2 nu (m/M)^n W(m) over m >= 2 (GANDALF's Lawson factor
    exp(-nu (m/M)^n dt) on g_m, m >= 2), so C(a) = D_nu(a)/eps from the state at each grid age;
  - -ln S_perp(3) = -ln S(3) + int_0^3 dC/S (step 9), S(3) interpolated in ln S between the midpoints 2.95 and 3.05.
eps is normalised as in a control variate, eps_eff = sum_i W_i(0)/(n T), with T = <W>/eps_cfg of the forced parent over
its final 50 tau_A and eps_cfg the configured injection rate (forcing.density.eps), not the measured one.
The scalar side is the same route on the scalar's tails (W of g_0 only, no collisions), with C1's accepted T_ps (the
scalar tail_sink.json's T_ps: <W_0>/<inj> past the spin-up). <W_0>/eps_cfg over the scalar parent's final 50 tau_A is
printed beside it: the 64^3 scalar parent injected 11% above eps_cfg over that window, so that reading is biased there.
r_dir = <gamma_sc>/<gamma_perp>. Errors: jackknife over single tails, each side, in quadrature.
Usage (from the repository root):
    uv run python studies/05-drain-time/code/stail_route_w.py <streaming parent dir[,its continuation]> <streaming tail config> \\
        <scalar parent dir> <scalar tail_sink.json> <data root> <tail run dir> [<tail run dir> ...]
The streaming tail config gives nu, n, M and eps_cfg; the scalar tail_sink.json gives the names of the scalar's tails,
found under <data root>. Prints one line per side and r_dir.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

AGE = 3.0
H = 0.1                  # tau_A: differencing step of W
WINDOW = 50.0


def ts_of(run: Path) -> dict:
    z = np.load(run / f"{run.name}.npz")
    return {k[4:]: np.asarray(z[k]) for k in z.files if k.startswith("ts__")}


def parent_T(runs: list[Path], m_only0: bool) -> float:
    """<W>/eps_cfg over the parent's final WINDOW tau_A, time-weighted by the sample spacing, with eps_cfg the
    configured density-forcing rate in the parent's own record (<run>/<run>.json, config.forcing.density.eps). For a
    run and its continuation, given as two folders, the two windows are pooled."""
    num, den, eps = 0.0, 0.0, set()
    for run in runs:
        eps.add(float(json.loads((run / f"{run.name}.json").read_text())["config"]["forcing"]["density"]["eps"]))
        ts = ts_of(run)
        t = ts["t"]
        W = ts["pWm"][:, 0] if m_only0 else ts["pWm"].sum(axis=1)
        keep = t >= t[-1] - WINDOW
        tk, Wk = t[keep], W[keep]
        num += float(np.trapezoid(Wk, tk))
        den += float(tk[-1] - tk[0])
    if len(eps) != 1:
        raise SystemExit(f"the parent's folders configure different injection rates: {sorted(eps)}")
    return num / den / eps.pop()


def on_grid(run: Path, grid: np.ndarray, rates: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """W and D_nu of one tail, linearly interpolated in age onto the grid."""
    ts = ts_of(run)
    a = ts["t"] - ts["t"][0]
    pW = ts["pWm"]
    W = pW[:, 0] if rates is None else pW.sum(axis=1)
    Dn = np.zeros_like(W) if rates is None else (pW * (2.0 * rates)[None, :]).sum(axis=1)
    return np.interp(grid, a, W), np.interp(grid, a, Dn)


def gamma(Ws: list[np.ndarray], Ds: list[np.ndarray], grid: np.ndarray, T: float) -> float:
    W, Dn = np.sum(Ws, axis=0), np.sum(Ds, axis=0)
    scale = T / W[0]                                  # 1/eps_eff, per unit of the ensemble sum
    S = scale * (W[:-1] - W[1:]) / H                  # at the midpoints
    mid = 0.5 * (grid[:-1] + grid[1:])
    C = scale * Dn
    k = int(np.searchsorted(mid, AGE))                # mid[k-1] < AGE <= mid[k]
    f = (AGE - mid[k - 1]) / (mid[k] - mid[k - 1])
    lnS3 = (1 - f) * np.log(S[k - 1]) + f * np.log(S[k])
    n = int(round(AGE / H))
    integral = float(np.sum((C[1:n + 1] - C[:n]) / S[:n]))
    return float((-lnS3 + integral) / AGE)


def side(runs: list[Path], T: float, rates: np.ndarray | None) -> tuple[float, float, int]:
    grid = np.round(np.arange(0.0, AGE + 2 * H + 1e-9, H), 10)
    data = [on_grid(r, grid, rates) for r in runs]
    Ws, Ds = [d[0] for d in data], [d[1] for d in data]
    g = gamma(Ws, Ds, grid, T)
    n = len(runs)
    jk = np.array([gamma([w for j, w in enumerate(Ws) if j != i], [d for j, d in enumerate(Ds) if j != i], grid, T)
                   for i in range(n)])
    return g, float(np.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2))), n


def main() -> int:
    par = [Path(x) for x in sys.argv[1].split(",")]
    cfg_path, sc_par, sc_json, root = (Path(x) for x in sys.argv[2:6])
    runs = [Path(x) for x in sys.argv[6:]]
    cfg = yaml.safe_load(cfg_path.read_text())
    M = int(cfg["velocity"]["M"])
    nu = float(eval(str(cfg["stepper"]["nu"]), {"sqrt": np.sqrt}))
    n_hyp = int(cfg["stepper"]["hyper_n"])
    m = np.arange(M + 1, dtype=float)
    rates = nu * (m / M) ** n_hyp
    rates[:2] = 0.0
    T = parent_T(par, m_only0=False)
    g, e, n = side(runs, T, rates)
    sc = json.loads(sc_json.read_text())
    found = {p.name: p for p in root.rglob("P1_*") if p.is_dir()}
    sc_runs = [found[x] for x in sc["tails"]]
    T_sc = float(sc["T_ps"])
    gs, es, ns = side(sc_runs, T_sc, None)
    T_w = parent_T([sc_par], m_only0=True)
    gw = side(sc_runs, T_w, None)[0]
    print(f"scalar, with <W_0>/eps_cfg over its parent's final 50 tau_A instead: T_ps = {T_w:.3f}, <gamma_sc> = {gw:.4f}")
    r = gs / g
    r_err = r * float(np.hypot(e / g, es / gs))
    print(f"streaming ({n} tails): T = {T:.3f}, <gamma_perp> = {g:.4f} +- {e:.4f}")
    print(f"scalar ({ns} tails): T_ps = {T_sc:.3f}, <gamma_sc> = {gs:.4f} +- {es:.4f}")
    print(f"route W: r_dir = {r:.3f} +- {r_err:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
