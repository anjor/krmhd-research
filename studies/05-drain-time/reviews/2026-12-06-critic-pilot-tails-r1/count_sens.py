"""Critic: sensitivity of the tail counts to the streaming block error e_st (from 4-5 blocks) and to e_T at N;
the e_T and e_st above which no number of tails reaches sigma_r <= 0.05; coverage of a 2-sigma interval with 4 dof."""
import numpy as np
from scipy.stats import chi2, t as tdist
g = {64: 0.5113931, 128: 0.3719012, 256: 0.2798401}
est = {64: 0.0183597 / 0.5113931, 128: 0.0162662 / 0.3719012, 256: 0.0067235 / 0.2798401}
xA, xAp, eT = 0.48248, 0.20306, 0.06 / 2.043
for N in (64, 128, 256):
    a = 3 * g[N]
    print(f"N={N}: e_st {est[N]:.4f}; route A' needs e_T < {np.sqrt(max(0, (0.0025 - est[N] ** 2)) ) * a:.4f} for any finite n")
    # chi2(3) 95% range of the 4-block SE, applied to e_st
    for f in (np.sqrt(3 / chi2.ppf(0.975, 3)), 0.8, 1.0, 1.1, 1.2, np.sqrt(3 / chi2.ppf(0.025, 3))):
        e = est[N] * f
        room = (0.0025 - e ** 2) * a ** 2
        nA = xA ** 2 / room if room > 0 else np.inf
        nAp = xAp ** 2 / (room - eT ** 2) if room - eT ** 2 > 0 else np.inf
        print(f"   e_st x{f:.2f} = {e:.4f}: n_A {nA:.0f}, n_A' {nAp:.0f}")
print(f"coverage of +-2 SE with t_4: {2 * tdist.cdf(2, 4) - 1:.3f};  t_4 0.975 quantile {tdist.ppf(0.975, 4):.3f}")
