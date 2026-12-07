"""Critic's independent recomputation of <gamma_perp> over ages 0..3 from the streaming tails (cumulative-loss route)."""
import sys, glob, json
from pathlib import Path
import numpy as np
from scipy.stats import t as st

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research")
S5 = ROOT / "studies/05-drain-time"

def ld(d):
    d = Path(d); z = np.load(d / f"{d.name}.npz")
    return {k[4:]: z[k] for k in z.files if k.startswith("ts__")}

def parent(d, win=50.0):
    ts = ld(d); t = ts["t"]; s = t >= t[-1] - win
    dt = ts["acc_sum_dt"][s]; eps = ts["acc_inj_g"][s].sum() / dt.sum()
    Wp = (ts["pWm"][s].sum(1) * dt).sum() / dt.sum(); Wr = (ts["Wm"][s].sum(1) * dt).sum() / dt.sum()
    Dp = ts["acc_loss_eta"][s].sum() / dt.sum(); Dn = ts["acc_loss_nu"][s].sum() / dt.sum()
    # block errors of T_st over 5 blocks
    tt = t[s]; ed = np.linspace(tt[0], tt[-1] + 1e-9, 6); tb = []; eb = []
    for lo, hi in zip(ed[:-1], ed[1:]):
        b = (tt >= lo) & (tt < hi); e = ts["acc_inj_g"][s][b].sum() / dt[b].sum(); eb.append(e)
        tb.append((ts["pWm"][s][b].sum(1) * dt[b]).sum() / dt[b].sum() / e)
    return dict(eps=eps, Wbar_pWm=Wp, Wbar_Wm=Wr, Dp=Dp, Dn=Dn, bal=(Dp + Dn) / eps, T_st=Wp / eps,
                T_st_rel=np.std(tb, ddof=1) / np.sqrt(5) / (Wp / eps), eps_rel=np.std(eb, ddof=1) / np.sqrt(5) / eps,
                tspan=(t[0], t[-1]), nsamp=s.sum())

GRID = np.linspace(0, 3.2, 3201)

def tail(d):
    ts = ld(d); t = ts["t"] - ts["t"][0]
    Lp = np.concatenate([[0], np.cumsum(ts["acc_loss_eta"][1:].sum(1))])
    Ln = np.concatenate([[0], np.cumsum(ts["acc_loss_nu"][1:].sum(1))])
    W = ts["pWm"].sum(1)
    # check: is t[k]-t[k-1] == acc_sum_dt[k]?
    chk = np.max(np.abs(np.diff(ts["t"]) - ts["acc_sum_dt"][1:]))
    budget = np.max(np.abs(np.diff(W) + np.diff(Lp) + np.diff(Ln)) / (np.diff(Lp) + np.diff(Ln)))
    budgetWm = np.max(np.abs(np.diff(ts["Wm"].sum(1)) + np.diff(Lp) + np.diff(Ln)) / (np.diff(Lp) + np.diff(Ln)))
    inj = np.abs(ts["acc_inj_g"][1:]).sum()
    return dict(name=Path(d).name, Lp=np.interp(GRID, t, Lp), Ln=np.interp(GRID, t, Ln), W=np.interp(GRID, t, W),
                W0=W[0], chk=chk, budget=budget, budgetWm=budgetWm, inj=inj)

def est(ts, eps, h=0.05):
    Lp = np.mean([s["Lp"] for s in ts], 0); Ln = np.mean([s["Ln"] for s in ts], 0)
    L = Lp + Ln
    # S(tau) = dL/dtau / eps by centred difference of width 2h (one-sided at tau=0: forward)
    def D(Lx, a):
        lo, hi = max(a - h, 0.0), a + h
        return (np.interp(hi, GRID, Lx) - np.interp(lo, GRID, Lx)) / (hi - lo)
    ages = np.linspace(0, 3, 301)
    Dp = np.array([D(Lp, a) for a in ages]); Dn = np.array([D(Ln, a) for a in ages])
    S = (Dp + Dn) / eps; C = Dn / eps
    # route i: step 9
    I = np.sum(np.diff(C) / (0.5 * (S[1:] + S[:-1])))
    g9 = (-np.log(S[-1]) + I) / 3
    # route ii: int gamma_perp = -int dDp/(Dp+Dn), with S(0) normalised by its measured value instead of 1
    g_alt = -np.sum(np.diff(Dp) / (0.5 * ((Dp + Dn)[1:] + (Dp + Dn)[:-1]))) / 3
    return dict(g9=g9, g_alt=g_alt, S0=S[0], S3=S[-1], C0=C[0], gtot=-np.log(S[-1]) / 3, gnu=-I / 3)

def jk(blocks, fn):
    nb = len(blocks); v = np.array([fn([s for j, b in enumerate(blocks) if j != k for s in b]) for k in range(nb)])
    return np.sqrt((nb - 1) / nb * np.sum((v - v.mean()) ** 2)), v

if __name__ == "__main__":
    for label, par_dir, pat in (("M64", "paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656", "stails-n64"),
                                ("M192", "paper/phase-velocity-slices/data/P1_forced-beta0p3-m192_20261110_110132", "stails-m192")):
        p = parent(ROOT / par_dir)
        print(label, {k: (float(v) if np.ndim(v) == 0 else v) for k, v in p.items()})
        dirs = sorted(glob.glob(str(S5 / "data" / pat / "P1_*")))
        ts = [tail(d) for d in dirs]
        for s in ts:
            print(f"  {s['name']}: W0={s['W0']:.4f} dtchk={s['chk']:.1e} budget(pWm)={s['budget']:.1e} budget(Wm)={s['budgetWm']:.1e} inj={s['inj']:.1e}")
        for nm, nrm in (("A'", lambda x: sum(s["W0"] for s in x) / len(x) / p["T_st"]), ("A", lambda x: p["eps"])):
            e = est(ts, nrm(ts))
            for blk in (1, 2):
                bl = [ts[k:k + blk] for k in range(0, len(ts), blk)]
                err, v = jk(bl, lambda x: est(x, nrm(x))["g9"])
                rel = p["T_st_rel"] if nm == "A'" else p["eps_rel"]
                tot = np.hypot(err, rel / 3)
                print(f"  route {nm} block {blk}: g9={e['g9']:.4f} g_alt(S0-normalised)={e['g_alt']:.4f} S0={e['S0']:.4f} "
                      f"S3={e['S3']:.4f} C0={e['C0']:.4f} gtot={e['gtot']:.4f} gnu={e['gnu']:.4f} jk={err:.4f} tot={tot:.4f} nb={len(bl)}")
