"""Scalar <gamma_sc> route A' from its 20 raw tails, exact window means of the g_0 loss, T_ps = 2.043 +- 0.06 as given."""
import json
from pathlib import Path
import numpy as np
S5 = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time")
names = json.loads((S5 / "runs/pilot-tails-n64-20-b1/tail_sink.json").read_text())["tails"]
found = {p.name: p for p in (S5 / "data").rglob("P1_*pilot*tail-n64*") if p.is_dir()}
Tps, Tpe = 2.043, 0.06
rows = []
for n in names:
    d = found[n]; z = np.load(d / f"{n}.npz")
    t = z["ts__t"] - z["ts__t"][0]
    L = np.concatenate([[0], np.cumsum(z["ts__acc_loss_eta"][1:, 0])])
    rate = lambda lo, hi: (np.interp(hi, t, L) - np.interp(lo, t, L)) / (hi - lo)
    rows.append((rate(2.95, 3.05), rate(2.9, 3.1), z["ts__pWm"][0, 0], rate(0, 0.05)))
D3, D3w, W0, D0 = map(np.array, zip(*rows))
g = lambda D, W: -np.log(Tps * D.sum() / W.sum()) / 3
def jk(f, blk):
    n = len(D3); bl = [list(range(i, min(i + blk, n))) for i in range(0, n, blk)]
    v = np.array([f(np.setdiff1d(np.arange(n), b)) for b in bl]); nb = len(bl)
    return np.sqrt((nb - 1) / nb * np.sum((v - v.mean()) ** 2))
for lab, D in (("+-0.05", D3), ("+-0.10", D3w)):
    gg = g(D, W0)
    print(lab, f"gamma_sc A' = {gg:.4f}", " ".join(f"b{b}: {np.hypot(jk(lambda k: g(D[k], W0[k]), b), Tpe / Tps / 3):.4f}" for b in (1, 2, 4)))
print("scalar S(0) = T_ps sum D0/sum W0 =", round(Tps * D0.sum() / W0.sum(), 4), "self-normalised gamma_sc =", round(-np.log(D3.sum() / D0.sum()) / 3, 4))
