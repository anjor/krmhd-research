"""Age-dependent sink fitted at each resolution, and the passive-scalar residence time it predicts.

For each beta_i = 0.3, M = 64 run of the T(N) series, fit P1's gamma(theta) = g0 + (g1 - g0)(1 - exp(-theta/t_c))
(1/tau_A; theta the age of the free energy in tau_A) to the measured D_perp(m)/W(m), 1 <= m <= M/2, with P1's
age model (paper/phase-velocity-slices/analysis/h1_age_model.py: linear hierarchy with the run's hypercollisions and
traced P(kappa)). The passive scalar removed by the same gamma has residence time T_ps = int_0^inf S dtheta,
S = exp(-int_0^theta gamma) (tau_A). Also reports the age by which 90% of the model's W at m = M/2 has been injected,
as a measure of the oldest age the fit samples. Writes studies/05-drain-time/runs/age_fit.json; leaves P1's files
untouched. Reads saved diagnostics only.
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
import p1lib as P  # noqa: E402

RUNS = ["P1_forced-beta0p3-m64_20261018_144656", "P1_forced-beta0p3-n96_20261019_200712",
        "P1_forced-beta0p3-n128_20261018_184515", "P1_forced-beta0p3-n256_20261031_115113"]
OUT = ROOT / "studies/05-drain-time/runs/age_fit.json"


def residence(t: np.ndarray, gam: np.ndarray) -> float:
    """int_0^inf S dt on the model's time grid, with the tail beyond its end taken at the final rate."""
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (gam[1:] + gam[:-1]) * np.diff(t))])
    S = np.exp(-cum)
    return float(np.trapezoid(S, t) + S[-1] / gam[-1])


def main() -> int:
    acc = P.load_config(str(ROOT / "paper/phase-velocity-slices/configs/h1_acceptance.yaml"))
    out = {}
    for rid in RUNS:
        d = AM.load(rid, acc)
        t, Eb = AM.green(d)
        mf = np.arange(1, d["M"] // 2 + 1)

        def resid(prm):
            W, D = AM.steady(t, Eb, AM.gamma_of(t, prm))
            return np.log(D[mf] / W[mf]) - np.log(d["q"][mf])

        fit = least_squares(resid, x0=[0.35, 0.65, 1.0], bounds=([0.0, 0.0, 0.01], [3.0, 3.0, 20.0]))
        prm = fit.x
        J = fit.jac
        dof = max(len(mf) - 3, 1)
        cov = np.linalg.pinv(J.T @ J) * float(np.sum(fit.fun ** 2)) / dof
        gam = AM.gamma_of(t, prm)
        tps = residence(t, gam)
        # gradient of T_ps in the parameters, for its fit error
        g = np.zeros(3)
        for k in range(3):
            h = 1e-5 * max(abs(prm[k]), 1e-3)
            pp = prm.copy(); pp[k] += h
            g[k] = (residence(t, AM.gamma_of(t, pp)) - tps) / h
        sig_tps = float(np.sqrt(g @ cov @ g))
        W, _ = AM.steady(t, Eb, gam)
        S = np.exp(-np.concatenate([[0.0], np.cumsum(0.5 * (gam[1:] + gam[:-1]) * np.diff(t))]))
        wtop = Eb[d["M"] // 2] * S
        age90 = float(t[np.searchsorted(np.cumsum(wtop) / wtop.sum(), 0.9)])
        invT = float(np.median(d["q"][2:17]))
        at_bound = [bool(np.isclose(prm[k], b)) for k, b in enumerate([0.0, 0.0, 0.01])] + \
                   [bool(np.isclose(prm[k], b)) for k, b in enumerate([3.0, 3.0, 20.0])]
        out[rid] = dict(N=d["N"], g0=prm[0], g1=prm[1], t_c=prm[2], sig=np.sqrt(np.diag(cov)).tolist(),
                        rms_ln=float(np.sqrt(np.mean(fit.fun ** 2))), T_ps_pred=tps, T_ps_pred_sig=sig_tps,
                        T=1 / invT, age90_top=age90, any_bound=any(at_bound))
        print(f"{d['N']:4d}^3: g0 {prm[0]:.3f}  g1 {prm[1]:.3f}  t_c {prm[2]:.3f} (+- {np.sqrt(cov[2, 2]):.3f})  "
              f"rms ln {out[rid]['rms_ln']:.3f}  bound {any(at_bound)}  |  T {1 / invT:.3f}  "
              f"T_ps pred {tps:.3f} +- {sig_tps:.3f}  |  90% age at m={d['M'] // 2}: {age90:.2f}")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(P._jsonable(out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
