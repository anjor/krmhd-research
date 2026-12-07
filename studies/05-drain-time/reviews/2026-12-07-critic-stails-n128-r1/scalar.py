"""Critic: the scalar's <gamma_sc> route A' over ages 0-3 at 128^3 from its ten tails; jackknife at blocks 1, 2, 5;
and r_dir against the streaming A' value with dof choices."""
import json, glob
import numpy as np
from scipy.stats import t as st
R = "/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/"
d = json.load(open(R + "runs/tails-n128/tail_sink.json"))
T = d["T_ps"]; Te = d["T_ps_err"]
found = {p.split("/")[-1]: p for p in glob.glob(R + "data/tails-n128/**/P1_*", recursive=True)}
ts = []
for n in d["tails"]:
    p = found[n]; q = np.load(f"{p}/{n}.npz"); t = q["ts__t"]-q["ts__t"][0]; dt = q["ts__acc_sum_dt"]
    with np.errstate(invalid="ignore", divide="ignore"):
        D = q["ts__acc_loss_eta"][:, 0]/dt
    m = (t[1:] >= 2.9) & (t[1:] < 3.1)
    ts.append((np.nanmean(D[1:][m]), q["ts__pWm"][0, 0]))
D3 = np.array([a for a, b in ts]); W0 = np.array([b for a, b in ts])
g = lambda idx: -np.log(T*D3[idx].sum()/W0[idx].sum())/3
gs = g(np.arange(10)); print("gamma_sc A'", gs)
for B in [1, 2, 5]:
    nb = 10//B; vals = np.array([g(np.array([i for i in range(10) if i//B != k])) for k in range(nb)])
    e = np.sqrt((nb-1)/nb*np.sum((vals-vals.mean())**2)); e = np.hypot(e, Te/T/3)
    for gp, ep, lab in [(0.3845, 0.0094, "A' step9"), (0.4108, 0.0209, "step8 (S0-normalised)")]:
        r = gs/gp; re = r*np.hypot(e/gs, ep/gp); tq = st.ppf(0.975, min(nb, 5)-1)
        print(f"block {B}: sc err {e:.4f}; vs {lab}: r={r:.3f} +- {re:.3f}, dof {min(nb,5)-1}, 95% {r-tq*re:.3f}-{r+tq*re:.3f}")
# lag-1 correlation of per-tail T D3/W0
x = T*D3/W0; print("per-tail S(3) A'", np.round(x, 4), "lag1 corr", np.corrcoef(x[:-1], x[1:])[0, 1])
