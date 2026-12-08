import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/code")
import stail_sink as ss
base = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/data")
for label, pat, Tst in (("M64", "stails-n64/P1_*", 1.603), ("M192", None, 1.878)):
    if pat: dirs = sorted(base.glob(pat))
    else: dirs = sorted(base.glob("stails-m192/P1_*")) + sorted(base.glob("stails-m192x/P1_*"))
    g = []
    for d in dirs:
        s = ss.tail(d)
        e = ss.estimate([s], s["W"][0] / Tst)
        g.append(e["gamma_perp"])
    g = np.array(g)
    print(label, np.round(g, 3))
    print(label, "mean %.4f sd %.4f se %.4f" % (g.mean(), g.std(ddof=1), g.std(ddof=1)/np.sqrt(len(g))))
    h = len(g)//2
    if label == "M64":
        a, b = g[:h], g[h:]
        print("halves", a.mean(), b.mean(), "diff/se", (a.mean()-b.mean())/np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b)))
