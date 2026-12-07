#!/usr/bin/env python
"""Advance one random, band-limited KRMHD state with gandalf_step (lawson_rk4) for a few steps at the parameters of
forced_beta0p3_m64.yaml (M = 64, Lambda = 6.22, beta_i = 0.3, nu (m/M)^6, eta (k/kmax)^4) and save the end fields.

Run under v0.8.1 and v0.9.2 interpreters. Modes (v0.9.2 only for the non-default ones):
  default  : as the driver calls it
  inplace  : krmhd.hermite.HERMITE_IN_PLACE_ENTRIES = 0, the in-place slice path a 512^3 M = 64 step takes on a GPU
  fftchunk : krmhd.spectral.IRFFTN_MAX_ENTRIES = 2 N^3, so the batched inverse FFT is split in groups (#219 path)
  nu101    : nu x 1.01 (planted, to show the comparison can see a 1% hypercollision change)
usage: python step_compare.py <scripts_dir> <mode> <out.npz> [N] [M] [nsteps]
"""
import sys

scripts, mode, out = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 16
M = int(sys.argv[5]) if len(sys.argv) > 5 else 64
nsteps = int(sys.argv[6]) if len(sys.argv) > 6 else 10
sys.path.insert(0, scripts)
import math

import numpy as np

import p1lib as P  # enables x64
import krmhd
from krmhd.timestepping import gandalf_step

if mode == "inplace":
    import krmhd.hermite as KH
    KH.HERMITE_IN_PLACE_ENTRIES = 0
elif mode == "fftchunk":
    import krmhd.spectral as KS
    KS.IRFFTN_MAX_ENTRIES = 2 * N**3

Lam = math.sqrt(5)  # step_compare.py at Lambda = sqrt5
beta = 0.3
nu = 30 * math.sqrt(0.5) * math.sqrt(0.3) * (1.01 if mode == "nu101" else 1.0)
box = P.Box(N, 1.0)
rng = np.random.default_rng(12345)


def rand_field(shape_extra=(), amp=1.0):
    x = rng.standard_normal((N, N, N) + shape_extra)
    f = np.fft.rfftn(x, axes=(0, 1, 2))
    kmag = np.sqrt(box.KP2 + box.KZ**2)[..., None] if shape_extra else np.sqrt(box.KP2 + box.KZ**2)
    f = f * np.where(kmag > 0, 1.0 / (1.0 + (kmag / (2 * np.pi * 2)) ** 3), 0.0)
    m = box.mask[..., None] if shape_extra else box.mask
    f = f * m
    return amp * f / np.sqrt(np.sum(np.abs(f) ** 2) / N**6)


zp = rand_field(amp=0.5)
zm = rand_field(amp=0.5)
g = rand_field((M + 1,), amp=0.5)
g = g * (1.0 + np.arange(M + 1) / 8.0)[None, None, None, :]  # weight on large m, to exercise the hypercollisions
state = P.make_state(box, zp, zm, g, Lam, beta, t=0.0)
dt = 2e-3
for _ in range(nsteps):
    state = gandalf_step(state, dt, eta=300.0, v_A=1.0, nu=nu, hyper_r=2, hyper_n=6, scheme="lawson_rk4",
                         eta_z=0.0, hyper_rz=1, closure="zero")
np.savez(out, zp=np.asarray(state.z_plus), zm=np.asarray(state.z_minus), g=np.asarray(state.g),
         version=krmhd.__version__ if hasattr(krmhd, "__version__") else "?")
print(mode, "done", getattr(krmhd, "__version__", "?"))
