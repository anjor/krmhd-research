#!/usr/bin/env python
"""Evaluate the GANDALF functions P1's diagnostics call (_krmhd_rhs_jit with eta = nu = 0, poisson_bracket_3d,
compute_streaming_matrix) on one random band-limited state at M = 64, Lambda = 6.22, beta_i = 0.3, and save them,
so the two versions can be compared.  usage: python rhs_compare.py <scripts_dir> <out.npz>"""
import math
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np
import jax.numpy as jnp

import p1lib as P
from krmhd.hermite import compute_streaming_matrix
from krmhd.physics import poisson_bracket_3d
from krmhd.timestepping import KRMHDFields, _krmhd_rhs_jit

N, M = 16, 64
Lam = -1 + 10 / 3 + math.sqrt(4 + 100 / 9)
beta = 0.3
box = P.Box(N, 1.0)
rng = np.random.default_rng(7)


def rf(extra=()):
    f = np.fft.rfftn(rng.standard_normal((N, N, N) + extra), axes=(0, 1, 2))
    return f * (box.mask[..., None] if extra else box.mask)


zp, zm, g = rf(), rf(), rf((M + 1,))
kx, ky, kz = (jnp.asarray(box.grid.kx), jnp.asarray(box.grid.ky), jnp.asarray(box.grid.kz))
mask = jnp.asarray(box.grid.dealias_mask)
d = _krmhd_rhs_jit(KRMHDFields(jnp.asarray(zp), jnp.asarray(zm), jnp.asarray(g), 0.0), kx, ky, kz, mask, 0.0, 1.0,
                   beta, 0.0, Lam, M, N, N, N, closure="zero")
pb = poisson_bracket_3d(jnp.asarray(zp), jnp.asarray(zm), kx, ky, N, N, N, mask)
T = np.array(compute_streaming_matrix(M, Lam, "zero"), dtype=float)
np.savez(sys.argv[2], dzp=np.asarray(d.z_plus), dzm=np.asarray(d.z_minus), dg=np.asarray(d.g), pb=np.asarray(pb), T=T)
print("ok")
