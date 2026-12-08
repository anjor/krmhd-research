"""Critic: Monte Carlo power of the scaled r_dir interval at true r = 0.90, with the scalar's absolute gamma error fixed
(gamma = -ln S/3, so a fixed relative error of S is a fixed absolute error of gamma), the streaming side sampled too,
and the interval recomputed from each sample's own r as scalar_split.py does."""
import numpy as np
from scipy.stats import t as st
gp,ep=0.4971,0.0077; rng=np.random.default_rng(0); n=400000
for lab,es in (("measured",0.0169),("pooled B (all scaled)",0.0308),("own B (all scaled)",0.0476),
               ("pooled B (common T_ps unscaled)",float(np.hypot(0.0137*1.83,0.0098))),("own B (common unscaled)",float(np.hypot(0.0137*2.82,0.0098)))):
    for dof in (19,4):
        q=st.ppf(0.975,dof); gs=rng.normal(0.9*gp,es,n); gpp=rng.normal(gp,ep,n); r=gs/gpp
        rerr=r*np.hypot(es/gs,ep/gpp); print(f"{lab} dof {dof}: es={es:.4f}, P(excl 1 | r=0.90)={np.mean((r+q*rerr<1)|(r-q*rerr>1)):.3f}")
