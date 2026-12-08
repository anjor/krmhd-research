"""Is the 5-vs-10 split of the M = 192 tails beyond chance? Permutation over all 5-subsets; matched-T_st normalisation;
S at the first sample interval (age ~0.007) vs the age-0 bin."""
import itertools, glob, sys
import numpy as np
sys.path.insert(0, ".")
from recompute import tail, est, parent, R, S5, AG, rate
pm = parent(R / "paper/phase-velocity-slices/data/P1_forced-beta0p3-m192_20261110_110132")
pe = parent(S5 / "data/fext-m192/P1_fext-m192_20261208_072810")
T = [tail(d) for d in sorted(glob.glob(str(S5 / "data/stails-m192/P1_*"))) + sorted(glob.glob(str(S5 / "data/stails-m192x/P1_*")))]
Tp = 1.8782
obs = est(T[5:], Tp)["gA"] - est(T[:5], Tp)["gA"]
obs8 = est(T[5:], Tp)["g8"] - est(T[:5], Tp)["g8"]
d, d8 = [], []
for c in itertools.combinations(range(15), 5):
    a = [T[i] for i in c]; b = [T[i] for i in range(15) if i not in c]
    d.append(est(b, Tp)["gA"] - est(a, Tp)["gA"]); d8.append(est(b, Tp)["g8"] - est(a, Tp)["g8"])
d, d8 = np.array(d), np.array(d8)
print(f"x10 - first5: A' {obs:+.4f}, perm p(|.|>=) = {np.mean(np.abs(d) >= abs(obs)):.3f}; step8 {obs8:+.4f}, p = {np.mean(np.abs(d8) >= abs(obs8)):.3f}")
# matched normalisation: each tail's eps_i = W_i(0)/T_parent(i)
Ti = [pm["T"]] * 5 + [pe["T"]] * 10
Dt = lambda s, a: rate(s, "lp", a) + rate(s, "ln", a)
eps_m = sum(s["W0"] / t for s, t in zip(T, Ti))
S3 = sum(Dt(s, 3.0) for s in T) / eps_m
Inu = est(T, Tp)["Inu"]
print(f"matched T_st: S3 = {S3:.4f}, <gamma_perp> = {-np.log(S3)/3 + Inu:.4f}")
# S at the first sample interval vs age-0 bin, both ensembles
for lab, TT, Tst in (("m192 pooled", T, Tp),):
    D1 = sum((s["lp"][1] + s["ln"][1]) / s["t"][1] for s in TT); W0 = sum(s["W0"] for s in TT)
    print(lab, "S(first interval) =", round(D1 * Tst / W0, 4), "S(bin 0-0.05) =", round(sum(Dt(s, 0.0) for s in TT) * Tst / W0, 4))
T64 = [tail(d) for d in sorted(glob.glob(str(S5 / "data/stails-n64/P1_*")))]
p64 = parent(R / "paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656")
D1 = sum((s["lp"][1] + s["ln"][1]) / s["t"][1] for s in T64); W0 = sum(s["W0"] for s in T64)
print("m64 S(first interval) =", round(D1 * p64["T"] / W0, 4), "S(bin) =", round(sum(Dt(s, 0.0) for s in T64) * p64["T"] / W0, 4))
# per-tail (self-normalised) single-tail g8 for the spread
print("per-tail g8:", np.round([est([s], Tp)["g8"] for s in T], 3))
print("per-tail D(0)T/W0 (orig/ext T):", np.round([Dt(s, 0.0) * t / s["W0"] for s, t in zip(T, Ti)], 3))
