"""Critic: T_ps = <W0>/<D_perp,0> over windows of the forced s=0 run, by an independent route (W0 integrated by trapezoid, D from loss/dt),
with block SE for several block counts and an alternative <W0>/eps."""
import sys, numpy as np, json
d = sys.argv[1]
z = np.load(f"{d}/{d.rstrip('/').split('/')[-1]}.npz")
t = z["ts__t"]; W = z["ts__pWm"][:,0]; dt = z["ts__acc_sum_dt"]; loss = z["ts__acc_loss_eta"][:,0]
keys=[k for k in z.files if k.startswith('ts__')]
print(keys)
print("n", len(t), "t range", t[0], t[-1], "median dt sample", np.median(np.diff(t)))
print("check acc_sum_dt == diff t:", np.max(np.abs(dt[1:]-np.diff(t))))
inj = [k for k in keys if 'inj' in k]
print(inj)
def T(lo,hi):
    s=(t>lo+1e-9)&(t<=hi+1e-9)
    # independent: trapezoid of W over [lo,hi] / total loss
    m=(t>=lo-1e-9)&(t<=hi+1e-9)
    Wbar=np.trapezoid(W[m],t[m])/(t[m][-1]-t[m][0])
    Dbar=loss[s].sum()/dt[s].sum()
    return Wbar/Dbar, Wbar, Dbar
for lo,hi in [(3,53),(53,103),(3,103)]:
    Tv,Wb,Db=T(lo,hi)
    out=[]
    for nb in (5,8,10):
        e=np.linspace(lo,hi,nb+1); b=np.array([T(a,c)[0] for a,c in zip(e[:-1],e[1:])])
        out.append((nb, round(b.std(ddof=1)/np.sqrt(nb),4)))
    print(f"t={lo}-{hi}: T_ps={Tv:.4f}, <W0>={Wb:.4f}, <D>={Db:.4f}, W(hi)-W(lo)={np.interp(hi,t,W)-np.interp(lo,t,W):.4f}, block SE {out}")
