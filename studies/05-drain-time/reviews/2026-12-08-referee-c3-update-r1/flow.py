import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/code")
import stail_sink as ss
base = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/data")
dirs = sorted(base.glob("stails-m192/P1_*")) + sorted(base.glob("stails-m192x/P1_*"))
g, u, ch = [], [], []
for d in dirs:
    s = ss.tail(d)
    z = np.load(d / f"{d.name}.npz"); ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
    t = ts["t"] - ts["t"][0]; sel = t <= 3.0
    e = ss.estimate([s], s["W"][0] / 1.878)
    g.append(e["gamma_perp"]); u.append(float(np.mean(ts["u_rms"][sel]))); ch.append(float(np.mean(ts["chi_out"][sel])))
    print(d.name.split("_")[1], round(g[-1],3), "u_rms(0-3)", round(u[-1],3), "chi_out", round(ch[-1],3), "kperp_mean", round(float(np.mean(ts["kperp_mean"][sel])),2))
g, u = np.array(g), np.array(u)
print("corr(gamma,u_rms)", np.corrcoef(g, u)[0,1], "u first5", u[:5].mean(), "u ten", u[5:].mean())
print("gamma/u first5", (g/u)[:5].mean(), "ten", (g/u)[5:].mean())
# parents
for p in [base/"fext-m192/P1_fext-m192_20261208_072810"]:
    z = np.load(p / f"{p.name}.npz"); ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
    t = ts["t"]; print(p.name, "t", t[0], t[-1], "u_rms mean", ts["u_rms"].mean(), "chi_out", ts["chi_out"].mean())
