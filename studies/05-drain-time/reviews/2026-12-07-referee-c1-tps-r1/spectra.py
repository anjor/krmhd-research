"""Referee check for C1: where in k_perp the scalar variance W_0 grows with N, and the flow's state at each N.

For each run: the final --width tau_A, time-weighted means of E_A, u_rms, the injection rates, the W_0 and E_A shell
spectra, W_0 summed over shell bands, the integrated autocorrelation time of p_0<g_0^2>, and T_ps in outer-scale
eddy times. Usage: uv run python <this> --width 50
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

RUNS = {
    64: "paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653",
    128: "studies/05-drain-time/data/controls/P1_control-s0-n128_20261206_005703",
    256: "studies/05-drain-time/data/controls/P1_control-s0-n256_20261206_005701",
}


def tavg(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.tensordot(w, x, axes=(0, 0)) / w.sum()


def acf_time(x: np.ndarray, dt: float) -> float:
    y = x - x.mean()
    n = len(y)
    f = np.fft.rfft(y, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[:n] / (y.var() * np.arange(n, 0, -1))
    # integrate to first zero crossing
    z = np.argmax(a < 0) if np.any(a < 0) else n
    return float(dt * (0.5 + a[1:z].sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=50.0)
    a = ap.parse_args()
    out = {}
    for N, d in RUNS.items():
        p = Path(d)
        z = np.load(p / f"{p.name}.npz")
        t, dts = z["ts__t"], z["ts__acc_sum_dt"]
        first = int(np.argmax(t >= t[-1] - a.width))
        sl = slice(first + 1, None)
        w = dts[sl]
        Tw = w.sum()
        nperp = z["nperp"]
        Wk = tavg(z["ts__Wmk"][sl, :, 0], w)
        Ek = tavg(z["ts__EAk"][sl], w)
        W0 = z["ts__pWm"][sl, 0]
        EA = tavg(z["ts__E"][sl], w)
        urms = tavg(z["ts__u_rms"][sl], w)
        epsA = z["ts__acc_inj_A"][sl].sum() / Tw
        epsg = z["ts__acc_inj_g"][sl].sum() / Tw
        Dp = z["ts__acc_loss_eta"][sl, 0].sum() / Tw
        W0m = tavg(W0, w)
        Tps = W0m / Dp
        tc = acf_time(W0, float(np.median(np.diff(t[sl]))))
        neff = Tw / (2 * tc)
        se = W0.std() / np.sqrt(neff) / W0m * Tps
        out[N] = dict(nperp=nperp, Wk=Wk, Ek=Ek)
        print(f"N={N}: window {t[first]:.1f}-{t[-1]:.1f}, E_A={EA:.4f}, u_rms={urms:.4f}, eps_A={epsA:.4f}, eps_g={epsg:.4f}, "
              f"W0={W0m:.4f}, sumWk={Wk.sum():.4f}, T_ps={Tps:.3f}, W0 std/mean={W0.std()/W0m:.3f}, tau_c(W0)={tc:.2f}, "
              f"n_eff={neff:.1f}, se(ACF)={se:.3f}, kperp_out={tavg(z['ts__kperp_out'][sl], w):.2f}, "
              f"u_out={tavg(z['ts__u_out'][sl], w):.3f}, chi_out={tavg(z['ts__chi_out'][sl], w):.3f}, nmax={int(z['nmax'])}")
        print(f"   T_ps*u_rms*2pi (outer eddy units, k=2pi) = {Tps*urms*2*np.pi:.3f};  T_ps * eps_A/E_A = {Tps*epsA/EA:.3f}")
    bands = [(0, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 200)]
    print("\nW_0 by shell band n (k_perp = 2 pi n):")
    print("band      " + "  ".join(f"N={N:4d}" for N in RUNS))
    for lo, hi in bands:
        row = []
        for N in RUNS:
            n = out[N]["nperp"]; m = (n >= lo) & (n <= hi)
            row.append(out[N]["Wk"][m].sum())
        print(f"{lo:3d}-{hi:3d}   " + "  ".join(f"{v:7.4f}" for v in row))
    print("\nE_A by shell band n:")
    for lo, hi in bands:
        row = []
        for N in RUNS:
            n = out[N]["nperp"]; m = (n >= lo) & (n <= hi)
            row.append(out[N]["Ek"][m].sum())
        print(f"{lo:3d}-{hi:3d}   " + "  ".join(f"{v:7.4f}" for v in row))
    print("\ncompensated W_0 shell spectrum n^(5/3) W(n) at selected n:")
    for n0 in [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 85]:
        row = []
        for N in RUNS:
            n = out[N]["nperp"]
            row.append(out[N]["Wk"][n == n0][0] * n0 ** (5 / 3) if np.any(n == n0) else np.nan)
        print(f"n={n0:3d}   " + "  ".join(f"{v:8.4f}" for v in row))
    print("\ncompensated E_A shell spectrum n^(5/3) E(n):")
    for n0 in [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 85]:
        row = []
        for N in RUNS:
            n = out[N]["nperp"]
            row.append(out[N]["Ek"][n == n0][0] * n0 ** (5 / 3) if np.any(n == n0) else np.nan)
        print(f"n={n0:3d}   " + "  ".join(f"{v:8.4f}" for v in row))


if __name__ == "__main__":
    main()
