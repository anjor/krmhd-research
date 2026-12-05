"""Block error of the streaming moments' mean sink rate <gamma> over ages 0..3 tau_A, at each N (beta_i = 0.3, M = 64).

For each run of the T(N) series, the window (as in code/age_fit.py, from P1's h1_acceptance.yaml) is cut into nb
equal blocks. In each block, W(m) and D_perp(m) are time averages and gamma(theta) = g0 + (g1 - g0)(1 - exp(-theta/t_c))
(1/tau_A, theta the age in tau_A) is fitted to D_perp/W over 1 <= m <= M/2 with P1's age model and the run's traced
P(kappa). <gamma> = (1/3) int_0^3 gamma. The error is the larger of the 4- and 5-block standard errors.
Writes studies/05-drain-time/runs/age_fit_blocks.json. Reads saved diagnostics only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper/phase-velocity-slices/analysis"))
sys.path.insert(0, str(ROOT / "paper/phase-velocity-slices/scripts"))
import h1_age_model as AM  # noqa: E402
import h1lib as H  # noqa: E402
import p1lib as P  # noqa: E402

RUNS = ["P1_forced-beta0p3-m64_20261018_144656", "P1_forced-beta0p3-n96_20261019_200712",
        "P1_forced-beta0p3-n128_20261018_184515", "P1_forced-beta0p3-n256_20261031_115113"]
A = 3.0


def block_q(rid: str, width: float, nb: int) -> list[np.ndarray]:
    """D_perp(m)/W(m) in each of nb equal blocks of the final `width` tau_A."""
    with np.load(P.DATA / rid / f"{rid}.npz") as z:
        ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
    t, dtk = ts["t"], ts["acc_sum_dt"]
    first = int(np.where(H.window_slice(t, width))[0][0])
    edges = np.linspace(t[first], t[-1], nb + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        i0 = int(np.searchsorted(t, a - 1e-9)); i1 = int(np.searchsorted(t, b + 1e-9)) - 1
        W = H.time_average(ts["pWm"][i0:i1 + 1], dtk[i0:i1 + 1], 0)
        D = ts["acc_loss_eta"][i0 + 1:i1 + 1].sum(0) / dtk[i0 + 1:i1 + 1].sum()
        out.append(D / W)
    return out


def mean_gamma(t, Eb, q, mf) -> tuple[float, np.ndarray]:
    def resid(prm):
        W, D = AM.steady(t, Eb, AM.gamma_of(t, prm))
        return np.log(D[mf] / W[mf]) - np.log(q[mf])
    fit = least_squares(resid, x0=[0.35, 0.65, 1.0], bounds=([0.0, 0.0, 0.01], [3.0, 3.0, 20.0]))
    th = np.linspace(0, A, 3001)
    return float(np.trapezoid(AM.gamma_of(th, fit.x), th) / A), fit.x


def main() -> int:
    acc = P.load_config(str(ROOT / "paper/phase-velocity-slices/configs/h1_acceptance.yaml"))
    res = {}
    for rid in RUNS:
        d = AM.load(rid, acc)
        meta = json.load(open(P.DATA / rid / f"{rid}.json"))
        width = float((acc.get("runs") or {}).get(rid, {}).get("window", meta["config"]["gates"]["steady_window"]))
        t, Eb = AM.green(d)
        mf = np.arange(1, d["M"] // 2 + 1)
        g_full, _ = mean_gamma(t, Eb, d["q"], mf)
        se = {}
        for nb in (4, 5):
            v = np.array([mean_gamma(t, Eb, q, mf)[0] for q in block_q(rid, width, nb)])
            se[nb] = float(v.std(ddof=1) / np.sqrt(nb))
            print(f"  {d['N']}^3, {nb} blocks: <gamma> = {np.round(v, 4).tolist()}")
        err = max(se.values())
        res[rid] = dict(N=d["N"], mean_gamma=g_full, se4=se[4], se5=se[5], err=err)
        print(f"{d['N']:4d}^3: <gamma>_0-3 = {g_full:.4f} +- {err:.4f} ({100 * err / g_full:.1f}%)")
    (ROOT / "studies/05-drain-time/runs/age_fit_blocks.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
