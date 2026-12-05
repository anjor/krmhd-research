"""Critic r2: exponential-approach form by scipy, profile of c_inf; chi2 relative to own min and to DSY p-free min 0.263."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
R = json.load(open(Path(__file__).with_name("errs.json"))); NS = ["64", "96", "128", "256"]
C = np.array([R[n]["c_T"] for n in NS]); KD = np.array([R[n]["kd"] for n in NS])
S = C * np.array([max(R[n]["rel_invT_4"], R[n]["rel_invT_5"]) for n in NS])
def chi(c):
    best = np.inf
    for k0 in np.geomspace(2, 2000, 40):
        r = least_squares(lambda q: (c - q[0] * np.exp(-KD / q[1]) - C) / S, [c, k0], bounds=([0, 0.5], [1e6, 1e6]))
        best = min(best, 2 * r.cost)
    return best
for c in (24.5, 25.0, 25.5, 25.9, 26.3, 27.0, 27.85, 29.2, 32.5):
    print(c, round(chi(c), 3))
