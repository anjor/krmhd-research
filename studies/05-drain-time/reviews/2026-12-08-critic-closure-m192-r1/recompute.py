"""Critic's independent recomputation of <gamma_perp> over ages 0..3 from the forcing-off tails.
Rates at age a from the cumulative loss integral (exact window means), step 8 integrated directly
(self-normalised) and step 9 with route A' normalisation; T_st from the parents, separate and pooled."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as st

R = Path("/Users/anjor/repos/anjor/krmhd-research")
S5 = R / "studies/05-drain-time"
H = 0.05
AG = np.round(np.arange(0, 3.0 + 1e-9, 0.1), 10)


def ts(d):
    d = Path(d)
    z = np.load(d / f"{d.name}.npz")
    return {k[4:]: z[k] for k in z.files if k.startswith("ts__")}


def tail(d):
    s = ts(d)
    t = s["t"] - s["t"][0]
    lp = np.concatenate([[0], np.cumsum(s["acc_loss_eta"][1:].sum(1))])
    ln = np.concatenate([[0], np.cumsum(s["acc_loss_nu"][1:].sum(1))])
    W = s["pWm"].sum(1)
    # budget: W(t_k)-W(t_k-1) = -(loss) + err ?
    dW = np.diff(W)
    loss = s["acc_loss_eta"][1:].sum(1) + s["acc_loss_nu"][1:].sum(1)
    bud = np.max(np.abs(dW + loss)) / np.max(np.abs(loss))
    sumdt = np.concatenate([[0], np.cumsum(s["acc_sum_dt"][1:])])
    return dict(name=Path(d).name, t=t, lp=lp, ln=ln, W0=W[0], W=W, bud=bud, tchk=np.max(np.abs(sumdt - t)))


def rate(s, key, a):
    lo, hi = max(0.0, a - H), a + H
    L = s[key]
    return (np.interp(hi, s["t"], L) - np.interp(lo, s["t"], L)) / (hi - lo)


def est(tl, T_st):
    Dp = np.sum([[rate(s, "lp", a) for a in AG] for s in tl], 0)
    Dn = np.sum([[rate(s, "ln", a) for a in AG] for s in tl], 0)
    Dt = Dp + Dn
    mid = 0.5 * (Dt[1:] + Dt[:-1])
    I_nu = np.sum(np.diff(Dn) / mid)                      # int dC/S (eps-free)
    g8 = (-np.log(Dt[-1] / Dt[0]) + I_nu) / 3             # step 8 integrated, self-normalised
    W0 = sum(s["W0"] for s in tl)
    S0 = Dt[0] * T_st / W0
    S3 = Dt[-1] * T_st / W0
    gA = (-np.log(S3) + I_nu) / 3                         # route A'
    return dict(g8=g8, gA=gA, S0=S0, S3=S3, Inu=I_nu / 3)


def jk(tl, blk, fn):
    bl = [tl[k:k + blk] for k in range(0, len(tl), blk)]
    nb = len(bl)
    v = np.array([fn([s for j, b in enumerate(bl) if j != k for s in b]) for k in range(nb)])
    return float(np.sqrt((nb - 1) / nb * np.sum((v - v.mean()) ** 2))), nb


def parent(d, window=50.0, nblk=5):
    s = ts(d)
    t = s["t"]
    sel = t >= t[-1] - window
    dt, inj, W = s["acc_sum_dt"][sel], s["acc_inj_g"][sel], s["pWm"][sel].sum(1)
    eps = inj.sum() / dt.sum()
    Wb = np.sum(W * dt) / dt.sum()
    Dp, Dn = s["acc_loss_eta"][sel].sum() / dt.sum(), s["acc_loss_nu"][sel].sum() / dt.sum()
    edges = np.linspace(t[sel][0], t[sel][-1] + 1e-9, nblk + 1)
    tb = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (t[sel] >= lo) & (t[sel] < hi)
        tb.append(np.sum(W[b] * dt[b]) / dt[b].sum() / (inj[b].sum() / dt[b].sum()))
    # W autocorrelation time
    w = W - W.mean()
    ac = np.correlate(w, w, "full")[len(w) - 1:] / (w @ w)
    tt = t[sel] - t[sel][0]
    tau_c = tt[np.argmax(ac < np.exp(-1))]
    return dict(t0=float(t[sel][0]), t1=float(t[-1]), eps=eps, T=Wb / eps, Wb=Wb, blocksT=tb,
                Terr=np.std(tb, ddof=1) / np.sqrt(nblk), DtotOverEps=(Dp + Dn) / eps, tau_c=tau_c,
                sel=(sel, W, dt, inj, t))


if __name__ == "__main__":
    pm192 = parent(R / "paper/phase-velocity-slices/data/P1_forced-beta0p3-m192_20261110_110132")
    pext = parent(S5 / "data/fext-m192/P1_fext-m192_20261208_072810")
    pm64 = parent(R / "paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656")
    for nm, p in (("m192 orig", pm192), ("m192 ext", pext), ("m64", pm64)):
        print(f"{nm}: window {p['t0']:.1f}-{p['t1']:.1f} eps {p['eps']:.4f} Wbar {p['Wb']:.4f} T_st {p['T']:.4f} +- "
              f"{p['Terr']:.4f} blocks {np.round(p['blocksT'], 3)} Dtot/eps {p['DtotOverEps']:.4f} W tau_c {p['tau_c']:.2f}")
    # pooled
    s1, s2 = pm192["sel"], pext["sel"]
    W = np.concatenate([s1[1], s2[1]]); dt = np.concatenate([s1[2], s2[2]]); inj = np.concatenate([s1[3], s2[3]])
    eps_p = inj.sum() / dt.sum(); Tpool = np.sum(W * dt) / dt.sum() / eps_p
    bt = pm192["blocksT"] + pext["blocksT"]
    Tpool_err = np.std(bt, ddof=1) / np.sqrt(len(bt))
    print(f"pooled T_st {Tpool:.4f} +- {Tpool_err:.4f} (10 blocks); eps {eps_p:.4f}")
    # simple diff of the two windows
    dT = pm192["T"] - pext["T"]; edT = np.hypot(pm192["Terr"], pext["Terr"])
    print(f"T_st orig - ext = {dT:.4f} +- {edT:.4f} ({dT / edT:.2f} sigma)")

    t192 = sorted(glob.glob(str(S5 / "data/stails-m192/P1_*"))) + sorted(glob.glob(str(S5 / "data/stails-m192x/P1_*")))
    t64 = sorted(glob.glob(str(S5 / "data/stails-n64/P1_*")))
    T192 = [tail(d) for d in t192 if Path(d).is_dir()]
    T64 = [tail(d) for d in t64 if Path(d).is_dir()]
    print("n192", len(T192), [s["name"][:22] for s in T192])
    print("budget max |dW+loss|/max loss", max(s["bud"] for s in T192 + T64), "t-sumdt", max(s["tchk"] for s in T192 + T64))
    print("W0 per tail m192:", np.round([s["W0"] for s in T192], 4))
    print("W0 per tail m64:", np.round([s["W0"] for s in T64], 4))

    out = {}
    for lab, tl, Ts in (("m64", T64, [("own", pm64["T"], pm64["Terr"])]),
                        ("m192 all15", T192, [("pooled", Tpool, Tpool_err), ("orig", pm192["T"], pm192["Terr"]),
                                              ("ext", pext["T"], pext["Terr"])]),
                        ("m192 first5", T192[:5], [("orig", pm192["T"], pm192["Terr"])]),
                        ("m192 x10", T192[5:], [("ext", pext["T"], pext["Terr"]), ("pooled", Tpool, Tpool_err)])):
        for tn, T, Te in Ts:
            e = est(tl, T)
            line = f"{lab:12s} T_st={tn:6s} {T:.4f}: S0={e['S0']:.4f} S3={e['S3']:.4f} g_nu={e['Inu']:.4f} gA'={e['gA']:.4f} g8(self)={e['g8']:.4f}"
            for blk in (1, 2, 3, 5):
                if len(tl) // blk < 2:
                    continue
                j, nb = jk(tl, blk, lambda x: est(x, T)["gA"])
                j8, _ = jk(tl, blk, lambda x: est(x, T)["g8"])
                line += f" | b{blk}: jkA'={j:.4f} tot={np.hypot(j, Te / T / 3):.4f} jk8={j8:.4f} nb={nb}"
            print(line)
            out[(lab, tn)] = (e, T, Te)
    # Delta and r_dir
    sc = json.loads((S5 / "runs/pilot-tails-n64-20-b1/tail_sink.json").read_text())
    gsc, esc = sc["routes"]["A'"]["mean_gamma"], sc["routes"]["A'"]["err"]
    e64, T64v, T64e = out[("m64", "own")]
    for tn in ("pooled", "orig", "ext"):
        e192, T, Te = out[("m192 all15", tn)]
        for blk192, blk64 in ((1, 1), (3, 2), (5, 5)):
            j192, nb192 = jk(T192, blk192, lambda x: est(x, T)["gA"])
            j64, nb64 = jk(T64, blk64, lambda x: est(x, T64v)["gA"])
            s192 = np.hypot(j192, Te / T / 3); s64 = np.hypot(j64, T64e / T64v / 3)
            D = e64["gA"] - e192["gA"]; sD = np.hypot(s192, s64)
            dof = min(nb192, nb64) - 1; tq = st.ppf(0.975, dof)
            r = gsc / e192["gA"]; rerr = r * np.hypot(esc / gsc, s192 / e192["gA"])
            dofr = min(nb192, 20) - 1; tr = st.ppf(0.975, dofr)
            print(f"T={tn:6s} blocks {blk192}/{blk64}: Delta={D:+.4f}+-{sD:.4f} dof {dof} 95% [{D - tq * sD:+.4f},{D + tq * sD:+.4f}]"
                  f"  r_dir={r:.4f}+-{rerr:.4f} dof {dofr} 95% [{r - tr * rerr:.4f},{r + tr * rerr:.4f}]")
        D8 = e64["g8"] - e192["g8"]
        print(f"   self-normalised (step 8) Delta={D8:+.4f}, g8_64={e64['g8']:.4f}, g8_192={e192['g8']:.4f}")
