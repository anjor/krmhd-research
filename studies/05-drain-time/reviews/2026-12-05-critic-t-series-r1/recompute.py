"""Critic recomputation of T, tau_nl, c_T, m_* and the step-8 fits from raw time series and snapshots."""
import json, glob, sys
from pathlib import Path
import numpy as np

REPO = Path("/Users/anjor/repos/anjor/krmhd-research")
DATA = REPO / "paper/phase-velocity-slices/data"
RUNS = {64: "P1_forced-beta0p3-m64_20261018_144656", 96: "P1_forced-beta0p3-n96_20261019_200712",
        128: "P1_forced-beta0p3-n128_20261018_184515", 256: "P1_forced-beta0p3-n256_20261031_115113"}

def avg_left(t, x, w):  # rectangle with interval weights w (time since previous sample), assigned to sample at end
    return np.tensordot(w, x, axes=(0, 0)) / w.sum()

res = {}
for N, run in RUNS.items():
    z = np.load(DATA / run / f"{run}.npz")
    meta = json.load(open(DATA / run / f"{run}.json"))
    st = meta["config"]["stepper"]
    eta, r = float(st["eta"]), int(st["hyper_r"])
    t = z["ts__t"]; tend = t[-1]
    keep = t >= tend - 50.0
    i0 = np.where(keep)[0][0]
    p = z["p"]; pWm = z["ts__pWm"]; Wm = z["ts__Wm"]; Wmk = z["ts__Wmk"]
    print(f"--- N={N} window t={t[i0]:.3f}..{tend:.3f}, samples {keep.sum()}, eta={eta}, r={r}, scheme={st['scheme']}, dt range {z['ts__dt'][keep].min():.2e}..{z['ts__dt'][keep].max():.2e}")
    print("   pWm vs p*Wm max rel:", float(np.nanmax(np.abs(pWm[keep][:, 1:] / (p[1:] * Wm[keep][:, 1:]) - 1))),
          " Wmk.sum vs pWm:", float(np.nanmax(np.abs(Wmk[keep].sum(1)[:, 2:33] / pWm[keep][:, 2:33] - 1))),
          " Wmk.sum vs Wm:", float(np.nanmax(np.abs(Wmk[keep].sum(1)[:, 2:33] / Wm[keep][:, 2:33] - 1))))
    # weights: (a) trapezoid in t over window; (b) acc_sum_dt interval weights for intervals ending inside window after i0
    tw = t[keep]
    wtr = np.zeros_like(tw); d = np.diff(tw); wtr[:-1] += d / 2; wtr[1:] += d / 2
    W_tr = np.tensordot(wtr, pWm[keep], axes=(0, 0)) / wtr.sum()
    Dp_tr = np.tensordot(wtr, z["ts__Dperp"][keep], axes=(0, 0)) / wtr.sum()
    sdt = z["ts__acc_sum_dt"][i0 + 1:]
    Dacc = z["ts__acc_loss_eta"][i0 + 1:].sum(0) / sdt.sum()
    print(f"   window length from acc_sum_dt {sdt.sum():.4f}, from t {tend - t[i0]:.4f}")
    m = np.arange(len(W_tr)); s = (m >= 2) & (m <= 16)
    # D from formula on Wmk with integer shells and with shell-mode-averaged k^4
    k1 = 2 * np.pi
    kmax2 = 2 * (((N - 1) // 3) * k1) ** 2
    nperp = z["nperp"]
    Wk_tr = np.tensordot(wtr, Wmk[keep], axes=(0, 0)) / wtr.sum()
    # mode-averaged (k/kmax)^4 per shell within dealiased box
    kx = np.arange(N // 2 + 1); ky = np.fft.fftfreq(N) * N
    KX, KY = np.meshgrid(kx, ky); kp = np.sqrt(KX**2 + KY**2)
    dealias = (np.abs(KX) <= (N - 1) // 3) & (np.abs(KY) <= (N - 1) // 3)
    sh = np.rint(kp).astype(int)
    f_int = (nperp * k1) ** 4 / kmax2 ** 2
    f_avg = np.array([np.mean(((kp[(sh == n) & dealias] * k1) ** 2 / kmax2) ** 2) if np.any((sh == n) & dealias) else 0 for n in nperp])
    D_int = (2 * eta * f_int[:, None] * Wk_tr).sum(0)
    D_avg = (2 * eta * f_avg[:, None] * Wk_tr).sum(0)
    Ws = Wk_tr.sum(0)
    T = {k: 1 / np.median((D / W)[s]) for k, (D, W) in dict(acc=(Dacc, W_tr), sampled=(Dp_tr, W_tr),
                                                          shell_int=(D_int, Ws), shell_avg=(D_avg, Ws)).items()}
    ko, uo = z["ts__kperp_out"][keep], z["ts__u_out"][keep]
    tau = 1 / (np.sum(wtr * ko) / wtr.sum() * np.sum(wtr * uo) / wtr.sum())
    tau_prod = 1 / (np.sum(wtr * ko * uo) / wtr.sum())
    x = np.sqrt(2.0 * m[(m >= 2) & (m <= 32)])
    y = np.log(W_tr[(m >= 2) & (m <= 32)] * x)
    A = np.vstack([np.ones_like(x), x]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    ell = -1 / c[1]; mstar = ell ** 2 / 2
    # fit-range sensitivity
    alt = {}
    for lo, hi in ((2, 24), (2, 40), (4, 32), (1, 32)):
        sel = (m >= lo) & (m <= hi); xx = np.sqrt(2.0 * m[sel])
        alt[(lo, hi)] = (-1 / np.polyfit(xx, np.log(W_tr[sel] * xx), 1)[0]) ** 2 / 2
    print("   T:", {k: round(float(v), 4) for k, v in T.items()}, f" tau_nl {tau:.5f} (avg of product {tau_prod:.5f})")
    print(f"   c_T(acc) {T['acc']/tau:.3f}  c_T(sampled) {T['sampled']/tau:.3f}  m_* {mstar:.2f}  alt ranges {{{', '.join(f'{k}:{v:.1f}' for k,v in alt.items())}}}")
    print("   D/W over m=2..16 (acc):", np.round((Dacc / W_tr)[s], 4))
    res[N] = dict(T=T, tau=tau, mstar=mstar, W=W_tr)
    # snapshot check of the dissipation law
    snaps = sorted(glob.glob(str(DATA / run / "snap_*.npz")))
    if snaps:
        zs = np.load(snaps[-1]); g = zs["g"]; ts_ = float(zs["t"])
        Nz, Ny, Nxh, M1 = g.shape
        KXs = 2 * np.pi * np.arange(Nxh)[None, None, :]; KYs = 2 * np.pi * (np.fft.fftfreq(Ny) * Ny)[None, :, None]
        k2 = KXs ** 2 + KYs ** 2
        kmax2s = (2 * np.pi * ((N - 1) // 3)) ** 2 * 2
        wx = np.full(Nxh, 2.0); wx[0] = 1.0
        if N % 2 == 0: wx[-1] = 1.0
        E = (np.abs(g.astype(np.complex128)) ** 2) * wx[None, None, :, None]
        Wsn = E.sum((0, 1, 2)); Dsn = 2 * eta * (((k2 / kmax2s) ** r)[..., None] * E).sum((0, 1, 2))
        j = int(np.argmin(np.abs(t - ts_)))
        ratio_ts = z["ts__Dperp"][j] / z["ts__pWm"][j]
        print(f"   snapshot {Path(snaps[-1]).name} t={ts_:.4f}, nearest sample t={t[j]:.4f}; D/W snapshot vs ts (m=2,8,16):",
              np.round((Dsn / Wsn)[[2, 8, 16]], 4), np.round(ratio_ts[[2, 8, 16]], 4),
              " max rel diff m=2..16:", float(np.max(np.abs((Dsn / Wsn)[2:17] / ratio_ts[2:17] - 1))))

# step 8
sig = np.array(json.load(open(DATA / "h1_resolution_n.json"))["0.3"]["T_of_N"]["sigma"])
Ns = np.array([64., 96., 128., 256.])
for lab in ("acc", "sampled"):
    y = np.array([res[N]["T"][lab] / res[N]["tau"] for N in RUNS])
    print(f"step 8 using c_T({lab}) =", np.round(y, 3), " sigma =", np.round(sig, 3))
    for name, col, x512 in (("log", np.log(Ns / 64), np.log(8.0)), ("level", -(Ns / 64) ** (-2 / 3), -(8.0) ** (-2 / 3))):
        X = np.vstack([np.ones(4), col]).T
        Wt = np.diag(1 / sig ** 2)
        cov = np.linalg.inv(X.T @ Wt @ X); coef = cov @ X.T @ Wt @ y
        chi2 = float(np.sum(((X @ coef - y) / sig) ** 2))
        v = np.array([1, x512]); pred = v @ coef; sp = np.sqrt(v @ cov @ v)
        print(f"   {name}: coef {coef[0]:.3f} {coef[1]:.3f} chi2 {chi2:.2f}, at 512 {pred:.2f} +- {sp:.2f} (scaled by sqrt(chi2/2): {sp*np.sqrt(max(chi2/2,1)):.2f})")
