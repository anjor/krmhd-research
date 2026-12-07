"""Critic r1: recompute <gamma_scalar> over ages 0-3 from the raw tail series, eps and T_ps from the controls.

Independent of tail_sink.py: loss rate at age 3 from accumulated loss / accumulated dt (time-weighted), checked
against -dW0/dt; eps from the control's accumulated g injection over t in (40, 90]; T_ps = <W0>/eps on the same window.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time")
A = 3.0


def load(npz: str) -> dict:
    z = np.load(npz)
    return {k[4:]: z[k] for k in z.files if k.startswith("ts__")}


def control(N: int) -> dict:
    d = glob.glob(str(ROOT / f"data/controls/P1_control-s0-n{N}_*/*.npz"))[0]
    ts = load(d)
    t = ts["t"]
    out = {}
    for lo, hi in [(40, 90)]:
        sel = (t > lo) & (t <= hi + 1e-9)
        sdt = ts["acc_sum_dt"][sel].sum()
        eps = ts["acc_inj_g"][sel].sum() / sdt
        loss_eta0 = ts["acc_loss_eta"][sel, 0].sum() / sdt
        loss_nu0 = ts["acc_loss_nu"][sel, 0].sum() / sdt
        loss_eta = ts["acc_loss_eta"][sel].sum() / sdt
        loss_nu = ts["acc_loss_nu"][sel].sum() / sdt
        # time-weighted mean of W0 over window using trapezoid on samples
        selw = (t >= lo) & (t <= hi + 1e-9)
        W0m = np.trapezoid(ts["pWm"][selw, 0], t[selw]) / (t[selw][-1] - t[selw][0])
        Wtot = np.trapezoid(ts["pWm"][selw].sum(1), t[selw]) / (t[selw][-1] - t[selw][0])
        Wm0 = np.trapezoid(ts["Wm"][selw, 0], t[selw]) / (t[selw][-1] - t[selw][0])
        # block T_ps: per-block W0/eps for nb blocks
        blocks = {}
        for nb in (2, 4, 5, 10):
            edges = np.linspace(lo, hi, nb + 1)
            vals = []
            for a, b in zip(edges[:-1], edges[1:]):
                s = (t > a) & (t <= b + 1e-9)
                sw = (t >= a) & (t <= b + 1e-9)
                e = ts["acc_inj_g"][s].sum() / ts["acc_sum_dt"][s].sum()
                w = np.trapezoid(ts["pWm"][sw, 0], t[sw]) / (t[sw][-1] - t[sw][0])
                vals.append(w / e)
            vals = np.array(vals)
            # ratio-of-means jackknife over blocks
            Eb, Wb = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                s = (t > a) & (t <= b + 1e-9)
                sw = (t >= a) & (t <= b + 1e-9)
                Eb.append(ts["acc_inj_g"][s].sum() / ts["acc_sum_dt"][s].sum())
                Wb.append(np.trapezoid(ts["pWm"][sw, 0], t[sw]) / (t[sw][-1] - t[sw][0]))
            Eb, Wb = np.array(Eb), np.array(Wb)
            jk = np.array([np.delete(Wb, i).mean() / np.delete(Eb, i).mean() for i in range(nb)])
            se_jk = np.sqrt((nb - 1) / nb * ((jk - jk.mean()) ** 2).sum())
            blocks[nb] = dict(vals=np.round(vals, 3).tolist(), se_mean=float(vals.std(ddof=1) / np.sqrt(nb)),
                              se_jk=float(se_jk), spread=float((vals.max() - vals.min()) / vals.mean()))
        out[(lo, hi)] = dict(eps=eps, loss_eta0=loss_eta0, loss_nu0=loss_nu0, loss_eta=loss_eta, loss_nu=loss_nu,
                             W0=W0m, Wtot=Wtot, Wm0=Wm0, T_ps=W0m / eps, blocks=blocks)
    # eps with interval rates per sample: also report the full-run eps
    return out[(40, 90)], ts


def tail(npz: str, age: float, hw: float = 0.1) -> dict:
    ts = load(npz)
    t = ts["t"] - ts["t"][0]
    sel = (t >= age - hw - 1e-9) & (t <= age + hw + 1e-9)
    sel[0] = False
    sdt = ts["acc_sum_dt"][sel].sum()
    Deta = ts["acc_loss_eta"][sel, 0].sum() / sdt
    Dnu = ts["acc_loss_nu"][sel, 0].sum() / sdt
    W0 = ts["pWm"][:, 0]
    # -dW0/dt at age from W0 values at age +- hw
    W_lo, W_hi = np.interp(age - hw, t, W0), np.interp(age + hw, t, W0)
    dW = -(W_hi - W_lo) / (2 * hw)
    # m=0 budget closure over the whole tail: W0(0) - W0(end) vs integrated loss
    s1 = np.arange(len(t)) > 0
    lost = ts["acc_loss_eta"][s1, 0].sum() + ts["acc_loss_nu"][s1, 0].sum()
    inj = ts["acc_inj_g"][s1].sum()
    return dict(t=t, W0=W0, Deta=Deta, Dnu=Dnu, dW=dW, W00=W0[0], W0A=np.interp(age, t, W0),
                budget=(W0[0] - W0[-1] - lost + inj) / max(W0[0] - W0[-1], 1e-30), inj=inj,
                D0p=ts["acc_loss_eta"][(t > 0) & (t <= 0.2 + 1e-9), 0].sum()
                / ts["acc_sum_dt"][(t > 0) & (t <= 0.2 + 1e-9)].sum(),
                tend=t[-1], W1=ts["pWm"][0, 1], Wm=ts["Wm"][0, 0])


def jk(vals_fn, n: int, block: int) -> float:
    blocks = [list(range(i, min(i + block, n))) for i in range(0, n, block)]
    est = np.array([vals_fn(np.setdiff1d(np.arange(n), b)) for b in blocks])
    nb = len(blocks)
    return float(np.sqrt((nb - 1) / nb * ((est - est.mean()) ** 2).sum())), nb


def main() -> None:
    stream = {128: (0.37190119728313603, 0.01626619773933925), 256: (0.27984005483514485, 0.00672347077683086)}
    for N in (128, 256):
        c, cts = control(N)
        print(f"=== N = {N}: control window 40-90: eps = {c['eps']:.5f}; m=0 eta loss {c['loss_eta0']:.5f}, nu loss "
              f"{c['loss_nu0']:.2e}; all-m eta {c['loss_eta']:.5f} nu {c['loss_nu']:.2e}; <W0> = {c['W0']:.4f} "
              f"(Wm[0] {c['Wm0']:.4f}, W total {c['Wtot']:.4f}); T_ps = {c['T_ps']:.4f}")
        for nb, b in c["blocks"].items():
            print(f"   T_ps blocks {nb}: {b['vals']} se(mean) {b['se_mean']:.3f} se(jk ratio) {b['se_jk']:.3f} "
                  f"spread {b['spread']:.3f}")
        files = sorted(glob.glob(str(ROOT / f"data/tails-n{N}/P1_tail-n{N}-t*/*.npz")))
        T = [tail(f, A) for f in files]
        n = len(T)
        DA = np.array([x["Deta"] for x in T])
        Dnu = np.array([x["Dnu"] for x in T])
        dW = np.array([x["dW"] for x in T])
        W00 = np.array([x["W00"] for x in T])
        D0p = np.array([x["D0p"] for x in T])
        print("  tails:", [Path(f).stem.split("_")[1] for f in files])
        print("  tail lengths", [round(x["tend"], 3) for x in T], "inj_g", [x["inj"] for x in T][:3])
        print("  m0 budget closure (rel):", np.round([x["budget"] for x in T], 5).tolist())
        print("  D_eta(3):", np.round(DA, 5).tolist())
        print("  -dW0/dt(3):", np.round(dW, 5).tolist())
        print("  D_nu0(3):", np.round(Dnu, 8).tolist())
        print("  W0(0):", np.round(W00, 4).tolist(), " mean/eps =", W00.mean() / c["eps"])
        print("  D(0-0.2)/eps:", np.round(D0p / c["eps"], 3).tolist(), "mean", (D0p / c["eps"]).mean())
        print("  W1(0)/W0(0) (pWm m=1):", np.round([x["W1"] / x["W00"] for x in T], 4).tolist())
        print("  W0(0) vs control W0 at that time:")
        lag = lambda v: np.corrcoef(v[:-1], v[1:])[0, 1]
        print(f"  lag-1 corr: D(3) {lag(DA):.3f}, W0(0) {lag(W00):.3f}, D(3)/W0(0) {lag(DA / W00):.3f}")
        eps, Tps = c["eps"], c["T_ps"]
        gs, gse = stream[N]
        for Tps_use, Tps_err in [(Tps, None)]:
            pass
        g_a = lambda idx: -np.log(DA[idx].mean() / eps) / A
        g_dw = lambda idx: -np.log(dW[idx].mean() / eps) / A
        g_r = lambda idx: -np.log(Tps * DA[idx].sum() / W00[idx].sum()) / A
        allidx = np.arange(n)
        for blk in (1, 2):
            for name, fn, extra in [("A", g_a, 0.0), ("A(-dW/dt)", g_dw, 0.0), ("A'", g_r, None)]:
                g = fn(allidx)
                se, nb = jk(fn, n, blk)
                for tps_err in ([0.11 if N == 128 else 0.15, 2 * (0.11 if N == 128 else 0.15)] if extra is None else [0.0]):
                    e = float(np.hypot(se, tps_err / Tps / A))
                    r = g / gs
                    er = r * np.hypot(e / g, gse / gs)
                    q = student_t.ppf(0.975, nb - 1)
                    lo, hi = r - q * er, r + q * er
                    rd = "differ" if (lo > 1 or hi < 1) else f"bound {max(1 - lo, hi - 1):.3f}"
                    print(f"  blk {blk} route {name:9s} (T_ps err {tps_err:.3f}): g = {g:.4f} +- {e:.4f} (jk {se:.4f}); "
                          f"r = {r:.3f} +- {er:.3f}, t({nb - 1}) = {q:.3f}: [{lo:.3f}, {hi:.3f}] {rd}")


if __name__ == "__main__":
    main()
