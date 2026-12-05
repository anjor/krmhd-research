"""Critic r2: brute-force profile of c_inf for the DSY form with p free, and alternative saturating forms.

Grid over (c_inf, x = (k_c)^p, p) with x on a log grid; no optimiser. Errors: own block errors (errs.json).
"""
import json
from pathlib import Path

import numpy as np

R = json.load(open(Path(__file__).with_name("errs.json")))
NS = ["64", "96", "128", "256"]
C = np.array([R[n]["c_T"] for n in NS]); KD = np.array([R[n]["kd"] for n in NS])
SIG = {
    "max45_invT": C * np.array([max(R[n]["rel_invT_4"], R[n]["rel_invT_5"]) for n in NS]),
    "max3-8_invT": C * np.array([max(R[n][f"rel_invT_{b}"] for b in (3, 4, 5, 6, 8)) for n in NS]),
    "max3-8_cT_tau": np.array([max(R[n][f"sig_cT_tau_{b}"] for b in (3, 4, 5, 6, 8)) for n in NS]),
    "const_0.75": np.full(4, 0.75),
}
cg = np.concatenate([np.arange(15, 100, 0.05), np.geomspace(100, 1e5, 400)[1:]])
lx = np.linspace(-15, 60, 3000)  # ln(k_c^p)


def prof_p(p, sig):
    """min over k_c of chi2 at each c on grid, for exponent p."""
    X = np.exp(lx)[:, None] * KD[None, :] ** (-p)          # (nx, 4)
    s = 2 / (1 + np.sqrt(1 + X))                            # model = c * s
    # for each x, chi2(c) = sum((c s - C)^2/sig^2): quadratic in c, evaluate on grid
    A = (s ** 2 / sig ** 2).sum(1); B = (s * C / sig ** 2).sum(1); D = (C ** 2 / sig ** 2).sum()
    chi = A[None, :] * cg[:, None] ** 2 - 2 * B[None, :] * cg[:, None] + D
    return chi.min(1)


def interval(prof, d):
    m = prof.min(); ins = cg[prof <= m + d]
    hi = "open" if ins.max() >= cg[-1] * 0.999 else f"{ins.max():.1f}"
    return f"{ins.min():.1f}-{hi}"


def dsy(sig, prange, label):
    ps = np.arange(prange[0], prange[1] + 1e-9, 0.02)
    allp = np.array([prof_p(p, sig) for p in ps])
    pp = allp.min(0); i = pp.argmin()
    pl = ps[allp[:, np.argmin(pp <= pp.min() + 4) if False else 0].argmin()]
    # p at the Delta chi2=1 and 4 lower edges
    edges = []
    for d in (1, 4):
        j = np.where(pp <= pp.min() + d)[0][0]
        edges.append(f"lower edge c={cg[j]:.1f} at p={ps[allp[:, j].argmin()]:.2f}")
    print(f"[{label}] p in {prange}: best c={cg[i]:.2f} p={ps[allp[:, i].argmin()]:.2f} chi2={pp[i]:.3f} | "
          f"D1 {interval(pp, 1)} | D4 {interval(pp, 4)} | {'; '.join(edges)}")
    return pp


for name, sig in SIG.items():
    print("sigma", name, np.round(sig, 3))
    dsy(sig, (0.8, 2.0), name)
    if name == "max45_invT":
        p43 = prof_p(4 / 3, sig); k = p43.argmin()
        print(f"  p=4/3: best {cg[k]:.2f} chi2 {p43[k]:.3f} D1 {interval(p43, 1)} D4 {interval(p43, 4)}")
        dsy(sig, (0.8, 4.0), name)
        dsy(sig, (0.8, 8.0), name)
        dsy(sig, (0.5, 2.0), name)
        dsy(sig, (1.0, 1.4), name + " (p from the E_A slopes)")

# Alternative saturating forms with the student's sigma
sig = SIG["max45_invT"]


def prof_generic(shape_fn, pgrid):
    """model = c - B*shape(kd; p) with B >= 0 free (linear); profile over B and p on the c grid."""
    best = np.full(cg.size, np.inf)
    for p in pgrid:
        f = shape_fn(KD, p)
        # chi2(c,B) = sum((c - B f - C)^2/sig^2); min over B>=0 analytically
        w = 1 / sig ** 2
        r = cg[:, None] - C[None, :]                       # (nc, 4)
        Bopt = (r * f * w).sum(1) / (f * f * w).sum()
        Bopt = np.clip(Bopt, 0, None)
        chi = (((r - Bopt[:, None] * f) ** 2) * w).sum(1)
        best = np.minimum(best, chi)
    return best


forms = {
    "exp: c - B exp(-kd/k0)": (lambda k, k0: np.exp(-k / k0), np.geomspace(1, 1e4, 600)),
    "stretched: c - B exp(-(kd/20)^s)": (lambda k, s: np.exp(-(k / 20.0) ** s), np.linspace(0.05, 3, 300)),
    "power: c - B kd^-q": (lambda k, q: k ** (-q), np.linspace(0.01, 6, 600)),
    "hyperbolic: c - B/(1+kd/k0)": (lambda k, k0: 1 / (1 + k / k0), np.geomspace(0.1, 1e4, 600)),
}
for lab, (fn, g) in forms.items():
    pr = prof_generic(fn, g); i = pr.argmin()
    print(f"[{lab}] best c={cg[i]:.2f} chi2={pr[i]:.3f} D1 {interval(pr, 1)} D4 {interval(pr, 4)}")

# leave-one-out with DSY p free
for drop in range(4):
    keep = [i for i in range(4) if i != drop]
    KD0, C0, S0 = KD.copy(), C.copy(), sig.copy()
    KD, C = KD0[keep], C0[keep]
    allp = np.array([prof_p(p, S0[keep]) for p in np.arange(0.8, 2.0001, 0.05)])
    pp = allp.min(0); i = pp.argmin()
    print(f"[drop N={NS[drop]}] DSY p free: best c={cg[i]:.1f} chi2={pp[i]:.3f} D1 {interval(pp, 1)} D4 {interval(pp, 4)}")
    KD, C = KD0, C0
# log form for reference
A = np.vstack([np.ones(4), np.log(KD)]).T / sig[:, None]
coef, *_ = np.linalg.lstsq(A, C / sig, rcond=None)
print("log form a + b ln kd: chi2 =", round(float(((A @ coef - C / sig) ** 2).sum()), 3))
