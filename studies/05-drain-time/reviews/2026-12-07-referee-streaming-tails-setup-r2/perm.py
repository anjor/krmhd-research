"""Referee r2: perpendicular loss rate per unit free energy by Hermite moment, D_perp(m)/W(m), and the mean k_perp^2
of W(m), in P1's 64^3 beta_i=0.3 parents at M=64 and M=192, over t >= 16. Also W(m) near the truncation.
If D_perp(m)/W(m) rises with m, the free energy that the M=64 hypercollisions remove (high m) carries a higher
perpendicular rate, so their selection lowers the survivor-weighted gamma_perp at M=64."""
import sys, numpy as np
for p in sys.argv[1:]:
    d = np.load(p, allow_pickle=True)
    t = d['ts__t']; sel = t >= 16
    sdt = d['ts__acc_sum_dt'][sel].sum()
    le = d['ts__acc_loss_eta'][sel].sum(axis=0) / sdt   # D_perp(m), time mean
    ln = d['ts__acc_loss_nu'][sel].sum(axis=0) / sdt
    W = d['ts__Wm'][sel].mean(axis=0)
    M = len(W) - 1
    Wmk = d['ts__Wmk'][sel].mean(axis=0)   # (shell, m)
    nsh = Wmk.shape[0]; k = np.arange(nsh)  # shell index ~ k_perp/k1
    kp2 = (Wmk * (k[:, None] ** 2)).sum(0) / Wmk.sum(0)
    print(p.split('/')[-1], 'M =', M)
    print('   m-bin      W share   Dperp/W   Dnu/W   <n_perp^2>_W')
    for a, b in [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 48), (48, 64), (64, 96), (96, 128), (128, 160), (160, 193)]:
        if a > M: break
        s = slice(a, min(b, M + 1))
        print('  [%3d,%3d)  %7.4f   %6.3f   %6.3f   %7.2f' % (a, min(b, M + 1), W[s].sum() / W.sum(), le[s].sum() / W[s].sum(),
              ln[s].sum() / W[s].sum(), (kp2[s] * W[s]).sum() / W[s].sum()))
    print('   total Dperp/W = %.3f, Dnu/W = %.3f;  W(M)/W = %.2e, W(M-8..M)/W = %.2e' % (le.sum() / W.sum(), ln.sum() / W.sum(), W[-1] / W.sum(), W[-9:].sum() / W.sum()))
    Es = d['ts__E_slice'][sel].mean(axis=0)
    print('   E_slice shape', Es.shape)
