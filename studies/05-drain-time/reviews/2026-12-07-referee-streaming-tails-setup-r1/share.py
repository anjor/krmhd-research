"""Share of the compressive loss taken by hypercollisions vs hyper-resistivity, and regime numbers,
in P1's beta_i=0.3 M=64 parents over t = 16..66 (the gate window)."""
import sys, numpy as np
for p in sys.argv[1:]:
    d = np.load(p, allow_pickle=True)
    t = d['ts__t']; sel = t >= 16
    sdt = d['ts__acc_sum_dt'][sel]
    inj = d['ts__acc_inj_g'][sel].sum(); le = d['ts__acc_loss_eta'][sel].sum(); ln = d['ts__acc_loss_nu'][sel].sum()
    print(p.split('/')[-1])
    print('  t range', t[0], t[-1], 'n', len(t))
    print('  eps_g = %.4f  D_perp = %.4f  D_nu = %.4f  share_nu = %.3f  (D_perp+D_nu)/eps = %.3f' % (
        inj/sdt.sum(), le/sdt.sum(), ln/sdt.sum(), ln/(le+ln), (le+ln)/inj))
    Wm = d['ts__Wm'][sel]; W = Wm.sum(axis=-1) if Wm.ndim == 2 else Wm
    print('  Wm shape', d['ts__Wm'].shape, ' <W> = %.4f  T_st = W/eps = %.3f' % (W.mean(), W.mean()/(inj/sdt.sum())))
    for k in ['u_rms','b_rms','chi_u','chi_z','kperp_mean','kpar_mean','kperp_out','kpar_out','E_plus','E_minus']:
        v = d['ts__'+k][sel]
        print('  %-10s mean %s' % (k, np.round(np.mean(v, axis=0), 4) if v.ndim <= 2 else v.shape))
    Wmean = Wm.mean(axis=0)
    print('  W(m) share m>=32: %.4f  m>=48: %.4f' % (Wmean[32:].sum()/Wmean.sum(), Wmean[48:].sum()/Wmean.sum()))
