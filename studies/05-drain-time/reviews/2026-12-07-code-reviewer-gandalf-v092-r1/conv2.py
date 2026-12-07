# conv.py with eta and nu from argv (python conv2.py <scripts_dir> <eta> <nu>), dt = 2e-3 ... 2.5e-4
"""Time-step convergence of gandalf_step (lawson_rk4) on v0.9.2 at M = 64, Lambda = 6.22, beta_i = 0.3, nu (m/M)^6,
eta (k/kmax)^4, from the random state of step_compare.py, to t = 0.04 at dt = 4e-3, 2e-3, 1e-3, 5e-4; also cond(P).
usage: python conv.py <scripts_dir>"""
import math, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import p1lib as P
from krmhd.hermite import compute_streaming_eigensystem
from krmhd.timestepping import gandalf_step
N, M = 16, 64
Lam = -1 + 10 / 3 + math.sqrt(4 + 100 / 9)
for L in (Lam, math.sqrt(5)):
    _, lam, Pm, Pinv = compute_streaming_eigensystem(M, L, "zero")
    print(f"Lambda {L:.4f}: cond(P) = {np.linalg.cond(np.asarray(Pm)):.3f}, max|Im lam| = {np.max(np.abs(np.imag(np.asarray(lam)))):.1e}")
box = P.Box(N, 1.0)
rng = np.random.default_rng(12345)
def rf(extra=(), amp=1.0):
    f = np.fft.rfftn(rng.standard_normal((N, N, N) + extra), axes=(0, 1, 2))
    k = np.sqrt(box.KP2 + box.KZ**2)
    if extra: k = k[..., None]
    f = f * np.where(k > 0, 1 / (1 + (k / (4 * np.pi)) ** 3), 0) * (box.mask[..., None] if extra else box.mask)
    return amp * f / np.sqrt(np.sum(np.abs(f) ** 2) / N**6)
zp, zm, g = rf(amp=0.5), rf(amp=0.5), rf((M + 1,), amp=0.5) * (1 + np.arange(M + 1) / 8)
nu = float(sys.argv[3])
T = 0.04
out = {}
for dt in (2e-3, 1e-3, 5e-4, 2.5e-4):
    st = P.make_state(box, zp, zm, g, Lam, 0.3)
    for _ in range(round(T / dt)):
        st = gandalf_step(st, dt, eta=float(sys.argv[2]), v_A=1.0, nu=nu, hyper_r=2, hyper_n=6, scheme="lawson_rk4", closure="zero")
    out[dt] = {k: np.asarray(getattr(st, a)) for k, a in (("zp", "z_plus"), ("g", "g"))}
dts = sorted(out, reverse=True)
for k in ("zp", "g"):
    e = [np.linalg.norm(out[dts[i]][k] - out[dts[i + 1]][k]) / np.linalg.norm(out[dts[-1]][k]) for i in range(3)]
    print(k, "successive differences", ", ".join(f"{x:.2e}" for x in e), "orders", ", ".join(f"{math.log2(e[i]/e[i+1]):.2f}" for i in range(2)))
