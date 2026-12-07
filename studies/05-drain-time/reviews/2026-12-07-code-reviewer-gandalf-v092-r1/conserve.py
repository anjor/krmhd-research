"""Ideal (eta = nu = 0) invariants of gandalf_step (lawson_rk4) at M = 64, beta_i = 0.3: E_A = sum w k_perp^2
(|z+|^2 + |z-|^2)/4 / N^6 and W = sum w p_m |g_m|^2 / N^6 (p_m from p1lib.make_slices), relative change to t = 0.02
at dt = 1e-3, 5e-4, 2.5e-4, from a smooth random state.  usage: python conserve.py <scripts_dir> <Lambda>"""
import math, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import p1lib as P
from krmhd.timestepping import gandalf_step
N, M = 16, 64
Lam = float(eval(sys.argv[2], {"sqrt": math.sqrt}))
box = P.Box(N, 1.0)
p = np.asarray(P.make_slices(M, Lam, "zero").p)
rng = np.random.default_rng(3)
def rf(extra=(), amp=1.0):
    f = np.fft.rfftn(rng.standard_normal((N, N, N) + extra), axes=(0, 1, 2))
    k = np.sqrt(box.KP2 + box.KZ**2)
    if extra: k = k[..., None]
    f = f * np.where(k > 0, np.exp(-(k / (2 * np.pi * 2)) ** 2), 0) * (box.mask[..., None] if extra else box.mask)
    return amp * f / np.sqrt(np.sum(np.abs(f) ** 2) / N**6)
zp, zm, g = rf(amp=0.3), rf(amp=0.3), rf((M + 1,), amp=0.3) * np.exp(-np.arange(M + 1) / 16)
def inv(st):
    a, b, c = (np.asarray(x) for x in (st.z_plus, st.z_minus, st.g))
    EA = np.sum(box.w * box.KP2 * (abs(a) ** 2 + abs(b) ** 2)) / 4 / N**6
    W = np.sum(box.w[..., None] * p * abs(c) ** 2) / N**6
    return EA, W
for dt in (1e-3, 5e-4, 2.5e-4):
    st = P.make_state(box, zp, zm, g, Lam, 0.3)
    E0, W0 = inv(st)
    for _ in range(round(0.02 / dt)):
        st = gandalf_step(st, dt, eta=0.0, v_A=1.0, nu=0.0, hyper_r=2, hyper_n=6, scheme="lawson_rk4", closure="zero")
    E1, W1 = inv(st)
    print(f"Lambda {Lam:.3f} dt {dt:.1e}: dE_A/E_A = {(E1-E0)/E0:+.2e}, dW/W = {(W1-W0)/W0:+.2e}")
