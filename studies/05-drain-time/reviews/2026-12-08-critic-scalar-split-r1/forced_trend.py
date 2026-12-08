"""Critic: the forced s=0 run's W0, injection and loss by 5-tau_A window, to see transients and trends behind the T_ps split."""
import numpy as np
F="paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653"
z=np.load(f"{F}/P1_forced-s0dt_20261126_195653.npz"); t=z["ts__t"]; W=z["ts__pWm"][:,0]; dt=z["ts__acc_sum_dt"]
L=z["ts__acc_loss_eta"][:,0]; I=z["ts__acc_inj_g"]; print("inj_g shape",I.shape); I=I[:,0] if I.ndim>1 else I
print("W0 at t=0,1,2,3,5,10:",[round(float(np.interp(x,t,W)),3) for x in (0,1,2,3,5,10)])
for lo in range(0,103,5):
    hi=min(lo+5,103); s=(t>lo+1e-9)&(t<=hi+1e-9); m=(t>=lo)&(t<=hi)
    Wb=np.trapezoid(W[m],t[m])/(hi-lo); print(f"{lo:3d}-{hi:3d}: <W0>={Wb:.3f} inj={I[s].sum()/dt[s].sum():.3f} D={L[s].sum()/dt[s].sum():.3f} T={Wb/(L[s].sum()/dt[s].sum()):.2f}")
for lo,hi in ((3,53),(53,103),(3,103),(8,53),(53,108)):
    s=(t>lo+1e-9)&(t<=hi+1e-9); print(lo,hi,"inj",round(I[s].sum()/dt[s].sum(),4),"D",round(L[s].sum()/dt[s].sum(),4))
