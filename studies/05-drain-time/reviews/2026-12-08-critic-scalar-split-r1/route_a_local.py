"""Critic: an independent route for the split. Route A with a local injection rate per tail: S(3) = sum_i D_i(3) / sum_i eps_i,
eps_i the forced run's injection rate of g_0 over a window before tail i's start (the injections that can survive to age 3),
so neither half's T_ps nor the tails' W0(0) enters. Jackknife over tails (block 1)."""
import glob, re, numpy as np
A=3.0; base="studies/05-drain-time/data"
dirs=sorted(glob.glob(f"{base}/pilot/P1_pilot-tail-n64-t*")+glob.glob(f"{base}/pilot2/P1_pilot2-tail-n64-t*"),key=lambda d:int(re.search(r"-t(\d{3})_",d).group(1)))
z=np.load("paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653/P1_forced-s0dt_20261126_195653.npz")
tf=z["ts__t"]; I=z["ts__acc_inj_g"]; dtf=z["ts__acc_sum_dt"]
def eps(lo,hi):
    s=(tf>lo+1e-9)&(tf<=hi+1e-9); return I[s].sum()/dtf[s].sum()
t0=[];DA=[]
for d in dirs:
    zz=np.load(f"{d}/{d.split('/')[-1]}.npz"); t=zz["ts__t"]-zz["ts__t"][0]; L=zz["ts__acc_loss_eta"][:,0]; dt=zz["ts__acc_sum_dt"]
    s=(t>A-0.1+1e-9)&(t<=A+0.1+1e-9); DA.append(L[s].sum()/dt[s].sum()); t0.append(int(re.search(r"-t(\d{3})_",d).group(1)))
t0=np.array(t0);DA=np.array(DA)
for lab,(a,b) in {"[t-8,t-3]":(8,3),"[t-10,t]":(10,0),"[t-6,t-2]":(6,2)}.items():
    E=np.array([eps(max(0,x-a),x-b) for x in t0])
    g=lambda idx:-np.log(DA[idx].sum()/E[idx].sum())/A
    def jk(idx):
        v=np.array([g(np.delete(idx,k)) for k in range(len(idx))]); n=len(v); return np.sqrt((n-1)/n*np.sum((v-v.mean())**2))
    h1=np.arange(10);h2=np.arange(10,20)
    D=g(h1)-g(h2);e=np.hypot(jk(h1),jk(h2))
    print(f"eps window {lab}: h1 {g(h1):.4f}+-{jk(h1):.4f}, h2 {g(h2):.4f}+-{jk(h2):.4f}, all {g(np.arange(20)):.4f}+-{jk(np.arange(20)):.4f}; split {D:+.4f}+-{e:.4f} = {D/e:.2f} sigma")
