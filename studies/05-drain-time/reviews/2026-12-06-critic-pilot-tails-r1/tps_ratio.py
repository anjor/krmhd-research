"""Critic: block error of T_ps as the ratio <W0>_b/<inj>_b (and /<D0>_b), by block length; corr of W0_b with inj_b."""
from pathlib import Path
import numpy as np
SRC = Path("/Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653")
z = np.load(SRC / f"{SRC.name}.npz")
t, W0 = z["ts__t"], z["ts__pWm"][:, 0]
inj, D0, sdt = z["ts__acc_inj_g"], z["ts__acc_loss_eta"][:, 0], z["ts__acc_sum_dt"]
Wint = np.concatenate([[0], np.cumsum(0.5 * (W0[1:] + W0[:-1]) * np.diff(t))])
I, D, S = np.cumsum(inj), np.cumsum(D0), np.cumsum(sdt)
for t0 in (3.019, 10.0, 20.0):
    for L in (5, 10, 20, 25):
        nb = int((103 - t0) // L)
        if nb < 3: continue
        e = [np.argmin(abs(t - (t0 + i * L))) for i in range(nb + 1)]
        Wb = np.diff(Wint[e]) / np.diff(t[e]); Ib = np.diff(I[e]) / np.diff(S[e]); Db = np.diff(D[e]) / np.diff(S[e])
        Tg = Wint[e[-1]] - Wint[e[0]]; Tg /= (I[e[-1]] - I[e[0]])
        # ratio-estimator residual SE
        resI = (Wb - Tg * Ib) / Ib.mean()
        print(f"t>{t0:5.1f} L={L:2d} nb={nb:2d}: T={Tg:.4f}; rel SE of W_b/global eps {Wb.std(ddof=1)/np.sqrt(nb)/Wb.mean():.4f}; "
              f"ratio-residual rel SE {resI.std(ddof=1)/np.sqrt(nb)/Tg:.4f}; W_b/D_b rel SE {(Wb/Db).std(ddof=1)/np.sqrt(nb)/(Wb/Db).mean():.4f}; "
              f"corr(W_b, inj_b) {np.corrcoef(Wb, Ib)[0,1]:.2f}; inj_b rel std {Ib.std(ddof=1)/Ib.mean():.3f}")
