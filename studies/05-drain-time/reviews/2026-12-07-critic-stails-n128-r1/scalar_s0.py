"""Critic: the scalar's own S(0) (route A' normalisation) and its S(0)-normalised <gamma_sc>, for a like-for-like
comparison with the streaming step-8 value."""
import json, glob
import numpy as np
R = "/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/"
d = json.load(open(R + "runs/tails-n128/tail_sink.json")); T = d["T_ps"]
found = {p.split("/")[-1]: p for p in glob.glob(R + "data/tails-n128/**/P1_*", recursive=True)}
D0, D3, W0 = [], [], []
for n in d["tails"]:
    q = np.load(f"{found[n]}/{n}.npz"); t = q["ts__t"]-q["ts__t"][0]; dt = q["ts__acc_sum_dt"]
    with np.errstate(invalid="ignore", divide="ignore"):
        D = (q["ts__acc_loss_eta"][:, 0]/dt)[1:]
    tt = t[1:]
    D0.append(np.nanmean(D[(tt >= 0) & (tt < 0.1)])); D3.append(np.nanmean(D[(tt >= 2.9) & (tt < 3.1)])); W0.append(q["ts__pWm"][0, 0])
D0, D3, W0 = map(np.array, (D0, D3, W0))
S0 = T*D0.sum()/W0.sum(); g8 = -np.log(D3.sum()/D0.sum())/3
print(f"scalar A' S(0) = {S0:.3f}; S(0)-normalised <gamma_sc> = {g8:.4f}; vs streaming step-8 0.4108: r = {g8/0.4108:.3f}")
