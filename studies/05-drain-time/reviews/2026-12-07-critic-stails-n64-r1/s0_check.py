"""Critic: S(0) on both sides, and the S(0)-normalised <gamma> with jackknife errors."""
import json, glob, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from recompute import ld, ROOT, S5, parent, tail, GRID, est
j = json.load(open(S5 / "runs/pilot-tails-n64-20-b1/tail_sink.json"))
found = {Path(p).name: Path(p) for p in glob.glob(str(S5 / "data/**/P1_*"), recursive=True)}
rows = []
for n in j["tails"]:
    ts = ld(found[n]); t = ts["t"] - ts["t"][0]
    rows.append(dict(W0=ts["pWm"][0, 0], L=np.interp(GRID, t, np.concatenate([[0], np.cumsum(ts["acc_loss_eta"][1:, 0])]))))
L = np.mean([r["L"] for r in rows], 0)
print("scalar S_sc(0..0.1) A' =", (np.interp(.1, GRID, L) / .1) * j["T_ps"] / np.mean([r["W0"] for r in rows]),
      " route A =", np.interp(.1, GRID, L) / .1 / j["eps"])
def gs(rs):
    L = np.mean([r["L"] for r in rs], 0); return -np.log((L[np.searchsorted(GRID, 3.1)] - L[np.searchsorted(GRID, 2.9)]) / .2 / (np.interp(.1, GRID, L) / .1)) / 3
v = np.array([gs([r for k, r in enumerate(rows) if k != i]) for i in range(20)]); print("scalar S0-normalised", gs(rows), "jk", np.sqrt(19 / 20 * np.sum((v - v.mean()) ** 2)))
for label, par_dir, pat in (("M64", "paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656", "stails-n64"),
                            ("M192", "paper/phase-velocity-slices/data/P1_forced-beta0p3-m192_20261110_110132", "stails-m192")):
    tl = [tail(d) for d in sorted(glob.glob(str(S5 / "data" / pat / "P1_*")))]
    f = lambda x: est(x, 1.0)["g_alt"]
    v = np.array([f([s for k, s in enumerate(tl) if k != i]) for i in range(len(tl))])
    print(label, "S0-normalised gamma_perp", round(f(tl), 4), "jk", round(float(np.sqrt((len(tl) - 1) / len(tl) * np.sum((v - v.mean()) ** 2))), 4))
