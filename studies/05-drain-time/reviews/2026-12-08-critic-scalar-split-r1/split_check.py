"""Critic: route A' <gamma_sc> = -ln(T_ps * sum D_i(3) / sum W0_i(0))/3 for each half of the 64^3 scalar's tails, recomputed from the
raw tail npz files with a time-weighted D(3) (accumulated loss over ages 2.9-3.1 / elapsed time), jackknife errors with blocks of 1 and 2,
the split, the Birge ratio, the scaled r_dir interval and the power, by Monte Carlo as well."""
import glob, re, json, numpy as np
from scipy.stats import t as st, norm
A=3.0
base="studies/05-drain-time/data"
dirs=sorted(glob.glob(f"{base}/pilot/P1_pilot-tail-n64-t*")+glob.glob(f"{base}/pilot2/P1_pilot2-tail-n64-t*"),
            key=lambda d:int(re.search(r"-t(\d{3})_",d).group(1)))
F="paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653"
zf=np.load(f"{F}/P1_forced-s0dt_20261126_195653.npz"); tf=zf["ts__t"]; Wf=zf["ts__pWm"][:,0]
t0s=[];W00=[];DA=[];DA2=[];Wf_at=[]
for d in dirs:
    z=np.load(f"{d}/{d.split('/')[-1]}.npz")
    t=z["ts__t"]-z["ts__t"][0]; W=z["ts__pWm"][:,0]; dt=z["ts__acc_sum_dt"]; L=z["ts__acc_loss_eta"][:,0]
    s=(t>A-0.1+1e-9)&(t<=A+0.1+1e-9)
    DA.append(L[s].sum()/dt[s].sum())
    # alternative: -dW/dt from W itself is not D (no inj, but nu loss too) -> keep only the loss-based one
    W00.append(W[0]); T0=int(re.search(r"-t(\d{3})_",d).group(1)); t0s.append(T0)
    Wf_at.append(np.interp(T0,tf,Wf))
t0s=np.array(t0s);W00=np.array(W00);DA=np.array(DA)
print("start t:",t0s.tolist())
print("W0(0) tail / W0 forced at t:",np.round(W00/np.array(Wf_at),4).tolist())
def g(Tps,idx): return -np.log(Tps*DA[idx].sum()/W00[idx].sum())/A
def jk(Tps,idx,blk):
    idx=np.array(idx); bl=[idx[i:i+blk] for i in range(0,len(idx),blk)]
    v=np.array([g(Tps,np.setdiff1d(idx,b)) for b in bl]); n=len(v)
    return np.sqrt((n-1)/n*np.sum((v-v.mean())**2))
h1=np.where(t0s<=55)[0]; h2=np.where(t0s>=60)[0]; al=np.arange(20)
T1,e1,T2,e2,Tp,ep=1.9377,0.0428,2.1333,0.0412,2.043,0.06
for lab,idx,T,eT in (("h1 own",h1,T1,e1),("h2 own",h2,T2,e2),("h1 pooled",h1,Tp,ep),("h2 pooled",h2,Tp,ep),("all pooled",al,Tp,ep)):
    j1=jk(T,idx,1); j2=jk(T,idx,2)
    print(f"{lab}: gamma={g(T,idx):.4f}, jk(1)={j1:.4f}, jk(2)={j2:.4f}, +T_ps: {np.hypot(j1,eT/T/A):.4f}")
# split
for lab,(a,b,ea,eb) in {"own":(g(T1,h1),g(T2,h2),np.hypot(jk(T1,h1,1),e1/T1/A),np.hypot(jk(T2,h2,1),e2/T2/A)),
                        "pooled":(g(Tp,h1),g(Tp,h2),jk(Tp,h1,1),jk(Tp,h2,1)),
                        "pooled jk2":(g(Tp,h1),g(Tp,h2),jk(Tp,h1,2),jk(Tp,h2,2))}.items():
    D=a-b;E=np.hypot(ea,eb); print(f"split {lab}: {D:+.4f} +- {E:.4f} -> {D/E:.2f} sigma")
# per-tail quantity and serial correlation
x=Tp*DA/W00
print("per-tail T D(3)/W0(0):",np.round(x,3).tolist())
xc=x-x.mean(); print("lag-1 autocorr of per-tail S(3) proxy:",round(float(np.sum(xc[1:]*xc[:-1])/np.sum(xc*xc)),3))
print("lag-1 autocorr of W0(0):",round(float(np.corrcoef(W00[1:],W00[:-1])[0,1]),3), "of D(3):",round(float(np.corrcoef(DA[1:],DA[:-1])[0,1]),3))
# r_dir and intervals
gp,ep_=0.497110641719017,0.007747357289185111
gsc=g(Tp,al); esc=np.hypot(jk(Tp,al,1),ep/Tp/A); r=gsc/gp
print(f"gsc={gsc:.4f}+-{esc:.4f}, r={r:.4f}")
nc=np.hypot(jk(Tp,al,1),0)
for B,lab in ((1,"meas"),(2.82,"own B"),(1.83,"pooled B")):
    for dof in (19,4):
        q=st.ppf(0.975,dof)
        es=esc*B; rr=r*np.hypot(es/gsc,ep_/gp)
        es_nc=np.hypot(nc*B,ep/Tp/A); rr2=r*np.hypot(es_nc/gsc,ep_/gp)
        pw=norm.cdf((1-q*rr-0.90)/rr)
        # MC power: true r=0.9, error rel scaled at r=0.9
        rng=np.random.default_rng(1); rel=rr/r; rs=0.9+rng.normal(0,0.9*rel,200000); hi=rs+q*rs*rel
        print(f"{lab} dof{dof}: r_err={rr:.4f}, 95% [{r-q*rr:.3f},{r+q*rr:.3f}], power(r=.9)={pw:.2f}, MC(rel err)={np.mean(hi<1):.2f}; "
              f"scaling only the non-common part: r_err={rr2:.4f} [{r-q*rr2:.3f},{r+q*rr2:.3f}] power={norm.cdf((1-q*rr2-0.9)/rr2):.2f}")
