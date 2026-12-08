"""Critic recompute: <gamma_perp> over ages 0..3 from the 20 M=64 tails, r_dir vs the scalar, window difference.
Independent code: integrates the loss accumulators over each age bin (energy lost / time), rather than averaging
per-sample rates; leave-one-out jackknife written here; variants of normalisation."""
import glob, sys
from pathlib import Path
import numpy as np
from scipy.stats import t as T

R = Path("/Users/anjor/repos/anjor/krmhd-research")
S5 = R / "studies/05-drain-time"
A = 3.0


def ld(d):
    d = Path(d); z = np.load(d / f"{d.name}.npz")
    return {k[4:]: z[k] for k in z.files if k.startswith("ts__")}


def parent(d, window=50.0):
    ts = ld(d); t = ts["t"]; sel = t >= t[-1] - window
    dt = ts["acc_sum_dt"][sel]; inj = ts["acc_inj_g"][sel]; W = ts["pWm"][sel].sum(1)
    # 5 blocks for errors
    tt = t[sel]; edges = np.linspace(tt[0], tt[-1] + 1e-9, 6); tb = []; eb = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (tt >= lo) & (tt < hi); e = inj[b].sum() / dt[b].sum(); eb.append(e)
        tb.append(np.sum(W[b] * dt[b]) / dt[b].sum() / e)
    return dict(dt=dt, inj=inj, W=W, t0=tt[0], t1=tt[-1], tb=np.array(tb), eb=np.array(eb),
                nsamp=len(tt), dtsamp=np.median(np.diff(tt)))


def pooled(ps):
    dt = np.concatenate([p["dt"] for p in ps]); inj = np.concatenate([p["inj"] for p in ps])
    W = np.concatenate([p["W"] for p in ps])
    eps = inj.sum() / dt.sum(); Tst = np.sum(W * dt) / dt.sum() / eps
    tb = np.concatenate([p["tb"] for p in ps]); eb = np.concatenate([p["eb"] for p in ps])
    se = lambda x: np.std(x, ddof=1) / np.sqrt(len(x))
    return eps, Tst, se(eb), se(tb)


def tail(d):
    ts = ld(d); t = ts["t"] - ts["t"][0]
    return dict(name=Path(d).name, t=t, dt=ts["acc_sum_dt"], Lp=ts["acc_loss_eta"].sum(1), Ln=ts["acc_loss_nu"].sum(1),
                L0=ts["acc_loss_eta"][:, 0], W=ts["pWm"].sum(1), W0=ts["pWm"][:, 0])


def bin_rate(s, key, a, hw):
    # energy lost in intervals closing within [a-hw, a+hw) divided by the time those intervals span
    t = s["t"][1:]; L = s[key][1:]; dt = s["dt"][1:]
    m = (t >= a - hw) & (t < a + hw)
    return L[m].sum() / dt[m].sum()


def gperp(tails, eps, hw=0.05, normS0=False):
    ages = np.round(np.arange(0, A + 1e-9, 2 * hw), 10)
    Dp = np.mean([[bin_rate(s, "Lp", a, hw) for a in ages] for s in tails], 0)
    Dn = np.mean([[bin_rate(s, "Ln", a, hw) for a in ages] for s in tails], 0)
    S = (Dp + Dn) / eps; C = Dn / eps
    integ = np.sum(np.diff(C) / (0.5 * (S[1:] + S[:-1])))
    lnS3 = np.log(S[-1] / S[0]) if normS0 else np.log(S[-1])
    return (-lnS3 + integ) / A, S[0], S[-1], integ / A


def jk(items, fn):
    n = len(items); v = np.array([fn(items[:k] + items[k + 1:]) for k in range(n)])
    return np.sqrt((n - 1) / n * np.sum((v - v.mean()) ** 2))


par0 = parent(R / "paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656")
parx = parent(S5 / "data/fext-m64/P1_fext-m64_20261208_140123")
for nm, p in (("parent", par0), ("ext", parx)):
    print(f"{nm}: window t = {p['t0']:.2f}-{p['t1']:.2f}, {p['nsamp']} samples, dt_samp {p['dtsamp']:.3f}")
EP = {"pooled": pooled([par0, parx]), "parent": pooled([par0]), "ext": pooled([parx])}
for k, v in EP.items():
    print(f"{k}: eps = {v[0]:.5f} +- {v[2]:.5f}, T_st = {v[1]:.4f} +- {v[3]:.4f}")

g1 = [tail(d) for d in sorted(glob.glob(str(S5 / "data/stails-n64/P1_stail-n64-t*")))
      if Path(d).is_dir()]
g2 = [tail(d) for d in sorted(glob.glob(str(S5 / "data/stails-n64x/P1_stail-n64x-t*"))) if Path(d).is_dir()]
print("group1:", [s["name"][13:17] for s in g1], "group2:", [s["name"][14:18] for s in g2])
print("tail lengths:", min(s["t"][-1] for s in g1 + g2), "samples dt", np.median(np.diff(g1[0]["t"])))
allt = g1 + g2

# scalar route A' from raw
sc_names = ["P1_pilot2-tail-n64-t010_20261206_005606", "P1_pilot2-tail-n64-t015_20261206_011649",
            "P1_pilot-tail-n64-t020_20261205_231105", "P1_pilot2-tail-n64-t025_20261206_013455",
            "P1_pilot2-tail-n64-t030_20261206_015403", "P1_pilot2-tail-n64-t035_20261206_021300",
            "P1_pilot-tail-n64-t040_20261205_233044", "P1_pilot2-tail-n64-t045_20261206_023233",
            "P1_pilot2-tail-n64-t050_20261206_025244", "P1_pilot2-tail-n64-t055_20261206_031158",
            "P1_pilot-tail-n64-t060_20261205_234948", "P1_pilot2-tail-n64-t065_20261206_033041",
            "P1_pilot2-tail-n64-t070_20261206_034945", "P1_pilot2-tail-n64-t075_20261206_040938",
            "P1_pilot-tail-n64-t080_20261206_000853", "P1_pilot2-tail-n64-t085_20261206_042913",
            "P1_pilot2-tail-n64-t090_20261206_044818", "P1_pilot2-tail-n64-t095_20261206_050719",
            "P1_pilot2-tail-n64-t100_20261206_052557", "P1_pilot-tail-n64-t103_20261206_002732"]
found = {p.name: p for p in (S5 / "data").rglob("P1_*tail-n64-t*") if p.is_dir()}
sc = [tail(found[n]) for n in sc_names]
T_ps, T_ps_err = 2.043, 0.06


def gsc(ss, hw=0.1):
    D3 = sum(bin_rate(s, "L0", 3.0, hw) for s in ss); W00 = sum(s["W0"][0] for s in ss)
    return -np.log(T_ps * D3 / W00) / A


gs = gsc(sc); gs_e = np.hypot(jk(sc, gsc), T_ps_err / T_ps / A)
gs05 = gsc(sc, 0.05)
print(f"scalar A': <gamma_sc> = {gs:.5f} +- {gs_e:.5f} (bins +-0.1); with bins +-0.05: {gs05:.5f}")
# scalar with blocks of 4
blk4 = [sc[k:k + 4] for k in range(0, 20, 4)]
def jkb(blocks, fn):
    n = len(blocks); v = np.array([fn([s for j, b in enumerate(blocks) if j != k for s in b]) for k in range(n)])
    return np.sqrt((n - 1) / n * np.sum((v - v.mean()) ** 2))
print(f"scalar jackknife err: blocks of 1 {jk(sc, gsc):.5f}, blocks of 4 {jkb(blk4, gsc):.5f}")


def run(tails, epsname, hw=0.05, normS0=False, label=""):
    eps0, Tst, ee, Te = EP[epsname]
    f = lambda ts: gperp(ts, sum(s["W"][0] for s in ts) / (len(ts) * Tst), hw, normS0)[0]
    g, S0, S3, gnu = gperp(tails, sum(s["W"][0] for s in tails) / (len(tails) * Tst), hw, normS0)
    ejk = jk(tails, f); e = np.hypot(ejk, 0 if normS0 else Te / Tst / A)
    fA = lambda ts: gperp(ts, eps0, hw, normS0)[0]
    gA = fA(tails); eA = np.hypot(jk(tails, fA), 0 if normS0 else ee / eps0 / A)
    print(f"{label} [{epsname} T_st, hw {hw}{', S3/S0' if normS0 else ''}]: A' {g:.5f} +- {e:.5f} (jk {ejk:.5f}); "
          f"S0 {S0:.4f} S3 {S3:.4f} gnu {gnu:.4f} | A {gA:.5f} +- {eA:.5f}")
    return g, e, ejk, gA, eA


print("--- all 20")
g, e, ejk, gA, eA = run(allt, "pooled", label="20")
for name, gg, ee in (("A'", g, e), ("A", gA, eA)):
    gsx = gs if name == "A'" else None
    if gsx is None:
        continue
    r = gs / gg; re_ = r * np.hypot(gs_e / gs, ee / gg); t19 = T.ppf(0.975, 19)
    print(f"r_dir {name} = {r:.4f} +- {re_:.4f}, 95% (dof 19) {r - t19 * re_:.4f}-{r + t19 * re_:.4f}; "
          f"dof 4: {r - T.ppf(.975, 4) * re_:.4f}-{r + T.ppf(.975, 4) * re_:.4f}")
for hw in (0.025, 0.1):
    run(allt, "pooled", hw=hw, label="20")
run(allt, "pooled", normS0=True, label="20")
run(allt, "ext", label="20")
run(allt, "parent", label="20")

print("--- windows")
res = {}
for ename in ("pooled", "parent", "ext"):
    a = run(g1, ename, label="g1"); b = run(g2, ename, label="g2"); res[ename] = (a, b)
an = run(g1, "pooled", normS0=True, label="g1"); bn = run(g2, "pooled", normS0=True, label="g2")
t9 = T.ppf(0.975, 9); t18 = T.ppf(0.975, 18)
(a, b) = res["pooled"]
d = a[0] - b[0]
print(f"Delta A' pooled T_st: {d:+.5f}; err with T_st err twice {np.hypot(a[1], b[1]):.5f}; "
      f"jk only (common T_st cancels) {np.hypot(a[2], b[2]):.5f}; 95% t9 {d - t9 * np.hypot(a[2], b[2]):+.4f} "
      f"to {d + t9 * np.hypot(a[2], b[2]):+.4f}; t18 {d - t18 * np.hypot(a[2], b[2]):+.4f} to {d + t18 * np.hypot(a[2], b[2]):+.4f}")
a, b = res["parent"][0], res["ext"][1]
d = a[0] - b[0]; ee = np.hypot(a[1], b[1])
print(f"Delta A' own T_st: {d:+.5f} +- {ee:.5f}, 95% t9 {d - t9 * ee:+.4f} to {d + t9 * ee:+.4f}")
d = an[0] - bn[0]; ee = np.hypot(an[2], bn[2])
print(f"Delta S3/S0 (no normalisation): {d:+.5f} +- {ee:.5f}, 95% t9 {d - t9 * ee:+.4f} to {d + t9 * ee:+.4f}")
(a, b) = res["pooled"]
d = a[3] - b[3]
print(f"Delta A pooled eps: {d:+.5f}")
# per-tail W(0) by group
print("W(0) g1 mean", np.mean([s["W"][0] for s in g1]), "g2 mean", np.mean([s["W"][0] for s in g2]))
