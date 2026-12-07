"""Critic: scalar <gamma_sc> (route A') from the raw scalar tails, and the streaming S(a) at early ages."""
import json, glob, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from recompute import ld, ROOT, S5, parent, tail, GRID
j = json.load(open(S5 / "runs/pilot-tails-n64-20-b1/tail_sink.json"))
found = {Path(p).name: Path(p) for p in glob.glob(str(S5 / "data/**/P1_*"), recursive=True)}
T = j["T_ps"]; rows = []
for n in j["tails"]:
    ts = ld(found[n]); t = ts["t"] - ts["t"][0]
    L = np.concatenate([[0], np.cumsum(ts["acc_loss_eta"][1:, 0])])
    rows.append(dict(W0=ts["pWm"][0, 0], L=np.interp(GRID, t, L), inj=np.abs(ts["acc_inj_g"][1:]).sum(), M=int(ts["pWm"].shape[1])))
def g(rs, h=0.1):
    L = np.mean([r["L"] for r in rs], 0); D = (np.interp(3 + h, GRID, L) - np.interp(3 - h, GRID, L)) / (2 * h)
    return -np.log(T * D / np.mean([r["W0"] for r in rs])) / 3
g0 = g(rows)
for blk in (1, 2, 4):
    bl = [rows[k:k + blk] for k in range(0, 20, blk)]; nb = len(bl)
    v = np.array([g([r for jj, b in enumerate(bl) if jj != k for r in b]) for k in range(nb)])
    jk = np.sqrt((nb - 1) / nb * np.sum((v - v.mean()) ** 2))
    print(f"scalar A' gamma_sc={g0:.4f} block {blk}: jk={jk:.4f} tot(with T_ps)={np.hypot(jk, j['T_ps_err']/T/3):.4f}")
print("scalar inj in tails max", max(r["inj"] for r in rows), "pWm columns", rows[0]["M"])
# early-age streaming S
for label, par_dir, pat in (("M64", "paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656", "stails-n64"),
                            ("M192", "paper/phase-velocity-slices/data/P1_forced-beta0p3-m192_20261110_110132", "stails-m192")):
    p = parent(ROOT / par_dir); tl = [tail(d) for d in sorted(glob.glob(str(S5 / "data" / pat / "P1_*")))]
    L = np.mean([s["Lp"] + s["Ln"] for s in tl], 0); epsA = np.mean([s["W0"] for s in tl]) / p["T_st"]
    out = []
    for a0, a1 in ((0, .02), (.02, .05), (.05, .1), (.1, .2), (.2, .3)):
        D = (np.interp(a1, GRID, L) - np.interp(a0, GRID, L)) / (a1 - a0); out.append(f"[{a0},{a1}] S_A'={D/epsA:.3f} S_A={D/p['eps']:.3f}")
    print(label, "; ".join(out))
    # sensitivity of g9 to the window half-width
    from recompute import est
    print(label, "g9(A') vs h:", {h: round(est(tl, epsA, h)["g9"], 4) for h in (0.02, 0.05, 0.1, 0.2)})
