"""Critic: refit the crossover form by brute-force grid; profile intervals; alternative forms and error sets."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).parent
R = json.load(open(HERE / "recompute.json"))
NS = ["64", "96", "128", "256"]
C = np.array([R[n]["c_T"] for n in NS])
KD = np.array([R[n]["kd"] for n in NS])
NN = np.array([64., 96., 128., 256.])
SIG_P1 = np.array([0.27583338893127024, 0.6044922038096534, 0.6432943088153019, 0.6164295300727908])
SIGS = {"P1 4-block 1/T": SIG_P1,
        "mine 4-block c_T incl tau": np.array([R[n]["sig_cT_4"] for n in NS]),
        "mine 5-block 1/T": np.array([R[n]["sig_invT_5"] for n in NS]),
        "mine 8-block 1/T": np.array([R[n]["sig_invT_8"] for n in NS]),
        "max(4,5,8) 1/T": np.max([[R[n][f"sig_invT_{b}"] for n in NS] for b in (4, 5, 8)], 0)}


def dsy(x, cinf, kc, p):
    return 2 * cinf / (1 + np.sqrt(1 + (kc / x) ** p))


def profile_grid(f, x, sig, cgrid, kgrid):
    """chi2 over a (c_inf, k_c) grid by brute force; returns min over k_c at each c_inf."""
    Cg, Kg = np.meshgrid(cgrid, kgrid, indexing="ij")
    m = f(x[None, None, :], Cg[..., None], Kg[..., None])
    chi = (((m - C) / sig) ** 2).sum(-1)
    return chi.min(1)


def interval(cgrid, prof, d):
    x0 = prof.min(); ins = cgrid[prof <= x0 + d]
    top = "open" if ins.max() >= cgrid[-1] - 1e-9 else f"{ins.max():.1f}"
    return f"{ins.min():.1f}-{top}"


cgrid = np.concatenate([np.arange(15, 100, 0.05), np.arange(100, 3000, 5.0)])
kgrid = np.exp(np.linspace(np.log(1e-2), np.log(1e7), 1500))

print("data k_d:", KD.round(2), "c_T:", C.round(3))
print("\n== DSY form, p = 4/3 (the study's), with each error set ==")
for name, sig in SIGS.items():
    prof = profile_grid(lambda x, c, k: dsy(x, c, k, 4 / 3), KD, sig, cgrid, kgrid)
    i = prof.argmin()
    print(f"{name:28s} sig={sig.round(3)} best c_inf={cgrid[i]:.2f} chi2={prof[i]:.3f}  "
          f"D1: {interval(cgrid, prof, 1)}  D4: {interval(cgrid, prof, 4)}")

print("\n== DSY form with other exponents p in (k_c/k_d)^p, P1 errors ==")
for p in (2 / 3, 1.0, 4 / 3, 2.0, 8 / 3, 4.0):
    prof = profile_grid(lambda x, c, k: dsy(x, c, k, p), KD, SIG_P1, cgrid, kgrid)
    i = prof.argmin()
    print(f"p={p:.3f} best c_inf={cgrid[i]:.2f} chi2={prof[i]:.3f} D1: {interval(cgrid, prof, 1)} D4: {interval(cgrid, prof, 4)}")
print("same form against N instead of k_d (p=4/3):")
prof = profile_grid(lambda x, c, k: dsy(x, c, k, 4 / 3), NN, SIG_P1, cgrid, kgrid)
i = prof.argmin(); print(f"   best c_inf={cgrid[i]:.2f} chi2={prof[i]:.3f} D1: {interval(cgrid, prof, 1)} D4: {interval(cgrid, prof, 4)}")

print("\n== power-law approach c_inf - B k_d^-q, P1 errors (linear in c_inf, B) ==")
for q in (1 / 3, 1 / 2, 2 / 3, 1.0, 4 / 3):
    A = np.stack([np.ones(4), -KD ** -q], 1) / SIG_P1[:, None]
    coef, *_ = np.linalg.lstsq(A, C / SIG_P1, rcond=None)
    cov = np.linalg.inv(A.T @ A)
    chi = float((((A @ coef) - C / SIG_P1)) ** 2 @ np.ones(4))
    print(f"q={q:.3f}: c_inf={coef[0]:.2f} +- {np.sqrt(cov[0, 0]):.2f}, chi2={chi:.3f}")
print("free q (3 params, 1 dof): profile of c_inf")
best = (np.inf, None)
prof = []
for c in cgrid[cgrid < 400]:
    bq = np.inf
    for q in np.linspace(0.02, 3, 600):
        col = KD ** -q
        Bv = np.sum((c - C) * col / SIG_P1 ** 2) / np.sum(col ** 2 / SIG_P1 ** 2)
        if Bv < 0:
            continue
        chi = np.sum(((c - Bv * col - C) / SIG_P1) ** 2)
        bq = min(bq, chi)
    prof.append(bq)
prof = np.array(prof); cg = cgrid[cgrid < 400]
print(f"   best c_inf={cg[prof.argmin()]:.2f} chi2={prof.min():.3f} D1: {interval(cg, prof, 1)} D4: {interval(cg, prof, 4)}")

print("\n== log form a + b ln k_d (no limit), P1 errors ==")
A = np.stack([np.ones(4), np.log(KD)], 1) / SIG_P1[:, None]
coef, *_ = np.linalg.lstsq(A, C / SIG_P1, rcond=None)
print(f"a={coef[0]:.2f} b={coef[1]:.2f} chi2={float(np.sum((A @ coef - C / SIG_P1) ** 2)):.3f}")

print("\n== leave-one-out with the DSY form, P1 errors: best c_inf, chi2 ==")
for j in range(4):
    keep = np.arange(4) != j
    Cg, Kg = np.meshgrid(cgrid, kgrid, indexing="ij")
    m = dsy(KD[keep][None, None, :], Cg[..., None], Kg[..., None], 4 / 3)
    chi = (((m - C[keep]) / SIG_P1[keep]) ** 2).sum(-1).min(1)
    print(f"drop N={NS[j]}: best c_inf={cgrid[chi.argmin()]:.2f} chi2={chi.min():.3f} D1: {interval(cgrid, chi, 1)} D4: {interval(cgrid, chi, 4)}")
