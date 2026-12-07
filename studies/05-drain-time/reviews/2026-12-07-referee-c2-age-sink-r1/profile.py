"""Referee check: the scalar's survival S(theta) = <D(theta)>/eps by age from the tails, against the streaming fit's
S(theta), at several ages, and the mean sink over sub-windows 0-1, 1-2, 2-3. Reads saved data only."""
import json, sys, glob
from pathlib import Path
import numpy as np
ST = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time")

def series(d):
    d = Path(d)
    z = np.load(d / f"{d.name}.npz")
    ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
    t = ts["t"] - ts["t"][0]
    D = ts["acc_loss_eta"][:, 0] / np.where(ts["acc_sum_dt"] > 0, ts["acc_sum_dt"], np.nan)
    return t[1:], D[1:], ts["pWm"][0, 0]

def S_st(th, p):
    g0, g1, tc = p
    # int_0^th gamma
    I = g0 * th + (g1 - g0) * (th - tc * (1 - np.exp(-th / tc)))
    return np.exp(-I)

cases = {64: ("pilot-tails-n64-20", "data/pilot2/P1_pilot2-tail-n64-t*/"),
         128: ("tails-n128", "data/tails-n128/P1_tail-n128-t*/"),
         256: ("tails-n256", "data/tails-n256/P1_tail-n256-t*/")}
fits = {v["N"]: [v["g0"], v["g1"], v["t_c"]] for v in json.loads((ST / "runs/age_fit.json").read_text()).values()}
ages = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
for N, (rd, pat) in cases.items():
    js = json.loads((ST / "runs" / rd / "tail_sink.json").read_text())
    eps = js["eps"]
    dirs = sorted(glob.glob(str(ST / pat)))
    rows = []
    for d in dirs:
        t, D, _ = series(d.rstrip("/"))
        rows.append([np.nanmean(D[np.abs(t - a) <= 0.1]) / eps for a in ages])
    R = np.array(rows)
    n = len(R)
    m = R.mean(0)
    jk = np.array([np.delete(R, i, 0).mean(0) for i in range(n)])
    se = np.sqrt((n - 1) / n * ((jk - jk.mean(0)) ** 2).sum(0))
    ss = S_st(ages, fits[N])
    print(f"N={N}: {n} tails, eps={eps}")
    print("  age      " + " ".join(f"{a:6.2f}" for a in ages))
    print("  S_scalar " + " ".join(f"{x:6.3f}" for x in m))
    print("  +-       " + " ".join(f"{x:6.3f}" for x in se))
    print("  S_stream " + " ".join(f"{x:6.3f}" for x in ss))
    print("  ratio    " + " ".join(f"{x:6.3f}" for x in m / ss))
    # mean gamma over sub-windows from the ensemble S
    for a, b in [(0.25, 1.0), (1.0, 2.0), (2.0, 3.0)]:
        ia, ib = list(ages).index(a), list(ages).index(b)
        gsc = -np.log(m[ib] / m[ia]) / (b - a)
        gst = -np.log(ss[ib] / ss[ia]) / (b - a)
        print(f"  <gamma> {a}-{b}: scalar {gsc:.3f}  stream {gst:.3f}  ratio {gsc/gst:.2f}")
