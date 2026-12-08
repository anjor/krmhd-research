import sys, glob
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/code")
import stail_sink as ss
base = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/data")
dirs = sorted(base.glob("stails-m192/P1_*")) + sorted(base.glob("stails-m192x/P1_*"))
Tst = 1.878
rows = []
for d in dirs:
    s = ss.tail(d)
    z = np.load(d / f"{d.name}.npz"); ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
    eps_i = s["W"][0] / Tst
    e = ss.estimate([s], eps_i)
    keys = [k for k in ts if k.lower().startswith("e") ][:12]
    EA = None
    for k in ("E_A", "EA", "energy_A", "E_alfven", "pE"):
        if k in ts: EA = ts[k]; break
    rows.append((d.name.split("_")[1], e["gamma_perp"], e["S0"], s["W"][0], None if EA is None else float(np.ravel(EA[0]).sum()), None if EA is None else float(np.mean([np.ravel(x).sum() for x in EA]))))
print("keys sample:", sorted(ts.keys())[:60])
for r in rows: print(r)
g = np.array([r[1] for r in rows]); print("first5 mean", g[:5].mean(), g[:5].std(ddof=1), "ten mean", g[5:].mean(), g[5:].std(ddof=1))
