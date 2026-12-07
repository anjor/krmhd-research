"""Direct checks of the two changed pieces against the reference code, on configurations the equivalence test does not
run: (1) WhiteForcing.make_increments inside a jit vs WhiteForcing.apply for every eps on/off combination over 5 steps
of varying dt (increments, keys, F_g_last); (2) make_fast_limits(pad=2) vs dt_limits (numpy, refined grid) on random
Hermitian band-limited fields at N = 32 and 64, and on a field with Nyquist-row content.  Usage: direct_checks.py <scripts dir>"""
import sys
sys.path.insert(0, sys.argv[1])
import h1lib as H, p1lib as P
import numpy as np, jax, jax.numpy as jnp

def fcfg(epsA, epsg):
    b = dict(generator="perp_lowkz", n_min=1, n_max=2, max_nz=1, include_nz0=False)
    return dict(alfven=dict(b, eps=epsA, seed=11), density=dict(b, eps=epsg, seed=12, moment=1))

worst = 0.0
for N in (32,):
    box = P.Box(N, 1.0)
    for epsA, epsg in ((0.3, 0.3), (0.0, 0.3), (0.3, 0.0), (0.0, 0.0)):
        p = np.array([1.0, 0.7, 0.4])
        fa, fb = H.WhiteForcing(box, fcfg(epsA, epsg), p), H.WhiteForcing(box, fcfg(epsA, epsg), p)
        sh = (N, N, N // 2 + 1)
        st = P.make_state(box, np.zeros(sh, complex), np.zeros(sh, complex), np.zeros(sh + (3,), complex), 2.236, 1.0, t=0.0)
        inc = jax.jit(fb.make_increments())
        zp, zm, g = st.z_plus, st.z_minus, st.g
        for k, dt in enumerate((0.01, 0.0123, 0.007, 0.011, 0.002)):
            st = fa.apply(st, dt)
            aA, ag = fb.amplitudes(dt)
            FA, Fg, fb.key_A, fb.key_g = inc(fb.key_A, fb.key_g, aA, ag, dt)
            if FA is not None:
                zp, zm = zp + FA, zm + FA
            if Fg is not None:
                g = g.at[..., 1].add(Fg); fb.F_g_last = Fg
            for name, x, y in (("zp", st.z_plus, zp), ("zm", st.z_minus, zm), ("g", st.g, g), ("Fg", fa.F_g_last, fb.F_g_last)):
                sc = max(float(jnp.abs(x).max()), 1e-300)
                d = float(jnp.abs(x - y).max()) / sc
                worst = max(worst, d)
                assert d < 1e-12 or float(jnp.abs(x).max()) == 0 and float(jnp.abs(y).max()) == 0, (epsA, epsg, k, name, d)
            assert np.array_equal(np.asarray(fa.key_A), np.asarray(fb.key_A)) and np.array_equal(np.asarray(fa.key_g), np.asarray(fb.key_g)), (epsA, epsg, k)
        print(f"forcing eps_A={epsA} eps_g={epsg}: 5 steps, increments/keys/F_g_last agree (worst rel {worst:.1e}); "
              f"|zp|max {float(jnp.abs(zp).max()):.3e} |g1|max {float(jnp.abs(g[...,1]).max()):.3e}")

rng = np.random.default_rng(1)
for N in (32, 64):
    box = P.Box(N, 1.0)
    full = H.make_fast_limits(box, 1.0, 1.7, pad=2)
    sh = (N, N, N // 2 + 1)
    for trial in range(3):
        def field():
            r = np.fft.irfftn(rng.standard_normal(sh) + 1j * rng.standard_normal(sh), s=(N, N, N), axes=(0, 1, 2))
            f = np.fft.rfftn(r, axes=(0, 1, 2))
            n = np.fft.fftfreq(N, 1.0 / N); nx = np.arange(N // 2 + 1)
            m = (np.abs(n)[:, None, None] <= N // 3) & (np.abs(n)[None, :, None] <= N // 3) & (nx[None, None, :] <= N // 3)
            return f * m / (1 + n[None, :, None] ** 2 + nx[None, None, :] ** 2)
        zp, zm = field(), field()
        if trial == 2:   # put content in the Nyquist rows: both drop it
            zp[N // 2] += 3.0; zp[:, N // 2] += 3.0
        ref = H.dt_limits(box, zp, zm, 1.0, 1.7)
        V, vp = (float(x) for x in full(jnp.asarray(zp), jnp.asarray(zm)))
        new = H.limits_from_maxima(box, V, vp)
        d = max(abs(new[k] - ref[k]) / abs(ref[k]) for k in ref)
        print(f"limits N={N} trial {trial}: V {ref['V_slice']:.6e} vs {V:.6e}, vp {ref['v_perp_max']:.6e} vs {vp:.6e}, max rel diff over all keys {d:.1e}")
        assert d < 1e-12
print("ALL DIRECT CHECKS PASS")
