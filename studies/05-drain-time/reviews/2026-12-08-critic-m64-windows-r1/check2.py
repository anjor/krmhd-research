"""Critic check 2: tails' W(0) against the parent's W at the start time; streaming jackknife with blocks of 2 and 4."""
import sys, re
sys.argv = ["x"]
exec(open("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-08-critic-m64-windows-r1/recompute.py").read().split('print("--- all 20")')[0])
p0 = ld(R / "paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656")
px = ld(S5 / "data/fext-m64/P1_fext-m64_20261208_140123")
for s in allt:
    ts0 = int(re.search(r"-t(\d+)_", s["name"]).group(1))
    src = p0 if ts0 <= 66 else px
    k = np.argmin(abs(src["t"] - ts0))
    print(s["name"][:18], f"W0 tail {s['W'][0]:.5f}  parent W(t={src['t'][k]:.3f}) {src['pWm'][k].sum():.5f}")
Tst = EP["pooled"][1]
f = lambda ts: gperp(ts, sum(s["W"][0] for s in ts) / (len(ts) * Tst))[0]
for b in (2, 4, 5):
    print(f"blocks of {b}: jk err {jkb([allt[k:k+b] for k in range(0, 20, b)], f):.5f}")
