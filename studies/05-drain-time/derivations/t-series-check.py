#!/usr/bin/env python
"""Route 1 for T(N) and m_*(N) at beta_i = 0.3 (derivations/t-series.md): the steps with P1's arrays and fit.

For each of the four runs, the drain time T (1/T = median over 2 <= m <= 16 of D_perp(m)/W(m), with D_perp the
accumulated exact hyperresistive loss over the final 50 tau_A and W the time-weighted mean free energy), c_T = T/tau_nl
with tau_nl = 1/(k_perp,out u_out), and the break m_* = ell_*^2/2 from P1's fit of W(m) sqrt(2m) ~ exp(-sqrt(2m)/ell_*)
over 2 <= m <= 32. Then the fits of T/tau_nl against N (log and levelling-off forms) and their predictions at 512^3.

Checks, one line each, PASS or FAIL; exits 1 on any FAIL:
  step 1-5: T/tau_nl reproduces P1's recorded value (h1_analysis.json of each run) to 0.5%;
  step 3:   the free-energy budget closes over the window: injected = D_perp + D_nu + change of W, to 2% of injection;
  step 3:   the accumulated D_perp agrees with the sampled instantaneous D_perp to 3% at each m in 2..16;
  step 6:   m_* at 64^3 and 256^3 is within 10% of the paper's 26 and 86 (section 7, "Dependence on resolution");
  step 7:   m_*(N)/m_*(64) / [T(N)/T(64)]^2 lies within 0.85..1.15.

Usage, from the repository root: uv run python studies/05-drain-time/derivations/t-series-check.py
Prints one row per run in the same format as t-series-route2.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "paper" / "phase-velocity-slices" / "data"
sys.path.insert(0, str(REPO / "paper" / "phase-velocity-slices" / "scripts"))
import p1lib as P  # noqa: E402,F401  (first: float64 JAX)
import h1lib as H  # noqa: E402

RUNS = {64: "P1_forced-beta0p3-m64_20261018_144656", 96: "P1_forced-beta0p3-n96_20261019_200712",
        128: "P1_forced-beta0p3-n128_20261018_184515", 256: "P1_forced-beta0p3-n256_20261031_115113"}
WIDTH = 50.0                        # tau_A, step 1
T_RANGE = (2, 16)                   # step 4
FIT_RANGE = (2, 32)                 # step 6
PAPER_MSTAR = {64: 26.0, 256: 86.0}  # P1 section 7, "Dependence on resolution"

fails = 0


def check(name: str, ok: bool, detail: str) -> None:
    global fails
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    fails += 0 if ok else 1


def measure(N: int) -> dict:
    run = RUNS[N]
    with np.load(DATA / run / f"{run}.npz") as z:
        ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
    t, dts = ts["t"], ts["acc_sum_dt"]
    first = int(np.where(H.window_slice(t, WIDTH))[0][0])                       # step 1
    sel = np.zeros(len(t), dtype=bool)
    sel[first + 1:] = True
    Tw = float(dts[sel].sum())
    W = H.time_average(ts["pWm"], dts, first)                                    # step 2
    Dperp = ts["acc_loss_eta"][sel].sum(0) / Tw                                  # step 3
    Dnu = ts["acc_loss_nu"][sel].sum(0) / Tw
    Dperp_sampled = H.time_average(ts["Dperp"], dts, first)
    m = np.arange(len(W))
    rng = (m >= T_RANGE[0]) & (m <= T_RANGE[1])
    T = 1.0 / float(np.median((Dperp / W)[rng]))                                 # step 4
    tau_nl = 1.0 / float(H.time_average(ts["kperp_out"], dts, first) * H.time_average(ts["u_out"], dts, first))
    # P1 averages k_perp,out and u_out separately (h1_pilot.py, `outer`)
    inj = float(ts["acc_inj_g"][sel].sum() / Tw)
    dW = float((ts["pWm"][-1].sum() - ts["pWm"][first].sum()) / Tw)
    ell = H.fit_decay(W, *FIT_RANGE)                                              # step 6
    return dict(N=N, T=T, tau_nl=tau_nl, c_T=T / tau_nl, ell=ell, m_star=ell ** 2 / 2, inj=inj, Dperp_sum=Dperp.sum(),
                Dnu_sum=Dnu.sum(), dW=dW, sampled_vs_exact=float(np.abs(Dperp_sampled / Dperp - 1)[rng].max()),
                recorded_c_T=json.load(open(DATA / run / "h1_analysis.json"))["outer"]["C"])


def fit_forms(N: np.ndarray, y: np.ndarray, sig: np.ndarray) -> dict:
    """Weighted least squares of the two forms of step 8; predictions at N = 512 with their 1-sigma errors."""
    out = {}
    for name, col in (("log", np.log(N / 64.0)), ("level", -(N / 64.0) ** (-2.0 / 3.0))):
        A = np.stack([np.ones_like(N), col], axis=1) / sig[:, None]
        coef, *_ = np.linalg.lstsq(A, y / sig, rcond=None)
        cov = np.linalg.inv(A.T @ A)
        x512 = np.array([1.0, np.log(8.0) if name == "log" else -(8.0 ** (-2.0 / 3.0))])
        chi2 = float(np.sum(((np.stack([np.ones_like(N), col], 1) @ coef - y) / sig) ** 2))
        out[name] = dict(coef=coef.tolist(), chi2=chi2, at512=float(x512 @ coef), sig512=float(np.sqrt(x512 @ cov @ x512)))
    return out


def main() -> int:
    rows = [measure(N) for N in RUNS]
    print("route 1   N    T        tau_nl   c_T      m_*")
    for r in rows:
        print(f"route 1 {r['N']:4d} {r['T']:8.4f} {r['tau_nl']:8.5f} {r['c_T']:8.3f} {r['m_star']:8.2f}")
    for r in rows:
        check(f"steps 1-5 c_T at {r['N']}^3 against P1's record", abs(r["c_T"] / r["recorded_c_T"] - 1) < 5e-3,
              f"{r['c_T']:.4f} vs {r['recorded_c_T']:.4f}")
        res = (r["inj"] - r["Dperp_sum"] - r["Dnu_sum"] - r["dW"]) / r["inj"]
        check(f"step 3 free-energy budget at {r['N']}^3", abs(res) < 0.02, f"residual {res:+.2e} of injection")
        check(f"step 3 accumulated vs sampled D_perp at {r['N']}^3", r["sampled_vs_exact"] < 0.03,
              f"largest relative difference {r['sampled_vs_exact']:.2e} over 2 <= m <= 16")
    by = {r["N"]: r for r in rows}
    for N, ref in PAPER_MSTAR.items():
        check(f"step 6 m_* at {N}^3 against the paper", abs(by[N]["m_star"] / ref - 1) < 0.10,
              f"{by[N]['m_star']:.1f} vs {ref}")
    for r in rows[1:]:
        q = (r["m_star"] / by[64]["m_star"]) / (r["T"] / by[64]["T"]) ** 2
        check(f"step 7 m_* ratio over T ratio squared at {r['N']}^3", 0.85 < q < 1.15, f"{q:.3f}")
    # step 8 with P1's block errors of T/tau_nl (h1_resolution_n.json, T_of_N.sigma)
    sig = np.array(json.load(open(DATA / "h1_resolution_n.json"))["0.3"]["T_of_N"]["sigma"])
    f = fit_forms(np.array([64.0, 96.0, 128.0, 256.0]), np.array([r["c_T"] for r in rows]), sig)
    for name, v in f.items():
        print(f"fit {name}: coef {v['coef'][0]:.3f} {v['coef'][1]:.3f}, chi2 {v['chi2']:.2f} (2 dof), "
              f"T/tau_nl at 512^3 {v['at512']:.2f} +- {v['sig512']:.2f}")
    gap = f["log"]["at512"] - f["level"]["at512"]
    print(f"gap between the forms at 512^3: {gap:.2f} tau_nl; block error of a 256^3 point: {sig[-1]:.2f}")
    print("PASS" if fails == 0 else f"FAIL ({fails})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
