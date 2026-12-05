"""The 64^3 anchor of the term T_tracks_Tps: T/T_ps on a matched window (check-in of 5 December 2026, decision 2(a)).

T is the cascade's drain time of the Hermite free energy, 1/median_{2<=m<=16}(D_perp(m)/W(m)), in tau_A, from the
beta_i = 0.3, M = 64 run at 64^3. T_ps is the passive scalar's residence time W(0)/D_perp(0), in tau_A, from the
s = 0 control at 64^3. Both are time averages over the same window: the series' final 50 tau_A of the streaming run,
which starts after the control's 15 tau_A fill-up. The error is the quadrature sum of the relative block errors of
1/T and of T_ps, for 4 and for 5 blocks; the anchor carries the larger.
Reads the raw .npz diagnostics; reruns without any simulation.
"""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[3] / "paper/phase-velocity-slices/data"
RUN_T = "P1_forced-beta0p3-m64_20261018_144656"
RUN_PS = "P1_forced-s0dt_20261126_195653"
WIDTH = 50.0          # tau_A, the window length of the T(N) series


def series(rid: str) -> dict[str, np.ndarray]:
    """Time series of one run: t, W(m) samples, and the per-interval accumulated injection and loss."""
    z = np.load(DATA / rid / f"{rid}.npz")
    return {k[4:]: z[k] for k in z.files if k.startswith("ts__")}


def window_avg(ts: dict[str, np.ndarray], a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Time-averaged W(m) (trapezoid on the sampled times) and perpendicular loss rate D_perp(m) over [a, b]."""
    t = ts["t"]
    i0 = int(np.searchsorted(t, a - 1e-9))
    i1 = int(np.searchsorted(t, b + 1e-9)) - 1
    dt = np.diff(t[i0:i1 + 1])
    span = dt.sum()
    W = np.tensordot(dt, 0.5 * (ts["pWm"][i0:i1] + ts["pWm"][i0 + 1:i1 + 1]), axes=(0, 0)) / span
    D = ts["acc_loss_eta"][i0 + 1:i1 + 1].sum(0) / span
    return W, D


def inv_T(ts: dict[str, np.ndarray], a: float, b: float) -> float:
    """1/T = median over 2 <= m <= 16 of D_perp(m)/W(m), in 1/tau_A."""
    W, D = window_avg(ts, a, b)
    m = np.arange(len(W))
    return float(np.median((D / W)[(m >= 2) & (m <= 16)]))


def T_ps(ts: dict[str, np.ndarray], a: float, b: float) -> float:
    """Residence time of the scalar, W(0)/D_perp(0), in tau_A."""
    W, D = window_avg(ts, a, b)
    return float(W[0] / D[0])


def block_rse(f, ts: dict[str, np.ndarray], a: float, b: float, nb: int) -> float:
    """Relative standard error of f from nb equal blocks of [a, b]."""
    edges = np.linspace(a, b, nb + 1)
    v = np.array([f(ts, edges[k], edges[k + 1]) for k in range(nb)])
    return float(v.std(ddof=1) / np.sqrt(nb) / v.mean())


def main() -> None:
    st, sp = series(RUN_T), series(RUN_PS)
    t = st["t"]
    b = float(t[-1])
    a = float(t[np.searchsorted(t, b - WIDTH - 1e-12)])
    T = 1.0 / inv_T(st, a, b)
    Tps = T_ps(sp, a, b)
    r = T / Tps
    print(f"window [{a:.3f}, {b:.3f}]  T = {T:.4f}  T_ps = {Tps:.4f}  T/T_ps = {r:.4f}")
    errs = {}
    for nb in (4, 5):
        e_T, e_ps = block_rse(inv_T, st, a, b, nb), block_rse(T_ps, sp, a, b, nb)
        errs[nb] = r * float(np.hypot(e_T, e_ps))
        print(f"  {nb} blocks: rel se 1/T {e_T:.4f}, T_ps {e_ps:.4f}; ratio +- {errs[nb]:.4f}")
    print(f"ratio_64 = {r:.3f} +- {max(errs.values()):.3f}")


if __name__ == "__main__":
    main()
