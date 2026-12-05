"""Critic: DSY form with the exponent p free (3 params, 1 dof) and p = 3/2; profile of c_inf. P1 errors."""
import json
from pathlib import Path
import numpy as np
R = json.load(open(Path(__file__).with_name("recompute.json")))
NS = ["64", "96", "128", "256"]
C = np.array([R[n]["c_T"] for n in NS]); KD = np.array([R[n]["kd"] for n in NS])
SIG = np.array([0.27583338893127024, 0.6044922038096534, 0.6432943088153019, 0.6164295300727908])
cg = np.concatenate([np.arange(18, 100, 0.1), np.arange(100, 2000, 10.0)])
kg = np.exp(np.linspace(np.log(1e-2), np.log(1e7), 1200))
def prof(p):
    Cg, Kg = np.meshgrid(cg, kg, indexing="ij")
    m = 2 * Cg[..., None] / (1 + np.sqrt(1 + (Kg[..., None] / KD) ** p))
    return (((m - C) / SIG) ** 2).sum(-1).min(1)
allp = np.array([prof(p) for p in np.linspace(0.8, 2.0, 25)])
pp = allp.min(0); i = pp.argmin()
def iv(d):
    ins = cg[pp <= pp.min() + d]; return f"{ins.min():.1f}-{'open' if ins.max() >= cg[-1] - 1e-9 else round(ins.max(), 1)}"
print(f"p free in [0.8,2]: best c_inf={cg[i]:.1f} chi2={pp[i]:.3f}  D1: {iv(1)}  D4: {iv(4)}")
print("best p per c_inf at 25, 31.4, 40, 50, 80:", [ (c, round(float(np.linspace(0.8,2,25)[allp[:, np.argmin(abs(cg-c))].argmin()]),2), round(float(pp[np.argmin(abs(cg-c))]),2)) for c in (25, 31.4, 40, 50, 80)])
p15 = prof(1.5); j = p15.argmin(); print(f"p=3/2: best c_inf={cg[j]:.2f} chi2={p15[j]:.3f}")
