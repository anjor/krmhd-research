"""Where P1's driver (paper/phase-velocity-slices/scripts/run_forced_turbulence.py) spends a step, at a config's N, M.

The driver's step timer covers gandalf_step and the accounting `post`; outside it are the forcing `fo.apply`, the
forced moment's energy `ea_wf`, the cheap CFL maxima every `limit_every` steps, the full limits `H.dt_limits` (numpy on
the host, on a grid refined twice) every `recompute_every` steps, and the samples every `sample_every` steps.

This script builds the driver's objects from a config and times, on random low-amplitude fields at a fixed dt (the
cost of a step does not depend on the fields' content):
  - the loop body as the driver writes it (same calls, same transfers to the host), wall seconds per step;
  - each part alone, synchronised with block_until_ready;
  - each occasional part per call, and amortised per step with the config's cadences.
Prints a table and writes JSON with --out.

Usage: uv run python studies/05-drain-time/code/profile_driver.py <config> [--steps K] [--out path.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "paper/phase-velocity-slices/scripts"))
import h1lib as H  # noqa: E402  (imports p1lib first: float64 JAX)
import p1lib as P  # noqa: E402
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from krmhd.timestepping import gandalf_step  # noqa: E402


def random_fields(box: P.Box, M: int, amp: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z+-, g with Gaussian entries below k_perp,max/2 and rms amplitude `amp` (linear, stable at the fixed dt)."""
    rng = np.random.default_rng(seed)
    shape = (box.N, box.N, box.N // 2 + 1)
    low = (box.KP2 < 0.25 * box.kperp_max ** 2)

    def one(extra: tuple = ()) -> np.ndarray:
        f = rng.standard_normal(shape + extra) + 1j * rng.standard_normal(shape + extra)
        f = f * (low[..., None] if extra else low)
        return amp * f * box._mb(f.ndim)              # inside the 2/3 band, as make_state requires
    return one(), one(), one((M + 1,))


def per_call(f, n: int) -> float:
    """Mean wall seconds of f() over n calls, each synchronised (after one warm-up call)."""
    jax.block_until_ready(f())
    t0 = time.perf_counter()
    for _ in range(n):
        jax.block_until_ready(f())
    return (time.perf_counter() - t0) / n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = P.load_config(args.config)
    v = cfg["velocity"]
    M, Lam, beta = int(v["M"]), P.parse_number(v["Lambda"]), P.parse_number(v["beta_i"])
    s = math.sqrt(beta)
    sl = P.make_slices(M, Lam, str(v["closure"]))
    tc = cfg["time"]
    umax = P.make_slices(int(tc.get("dt_umax_M", M)), Lam, str(v["closure"])).umax
    box = P.Box(int(cfg["box"]["N"]), float(cfg["box"]["L"]))
    sp = P.StepParams.from_config(cfg["stepper"])
    every, fast_every, s_every = int(tc["recompute_every"]), int(tc.get("limit_every", tc["recompute_every"])), \
        int(tc["sample_every"])
    fo = H.WhiteForcing(box, cfg["forcing"], sl.p)
    fo.eps_g = fo.eps_g or 1.0          # time the density forcing even in a forcing-off tail config
    mf = fo.moment
    zp, zm, g = random_fields(box, M, 1e-3, 1)
    state = P.make_state(box, zp, zm, g, Lam, beta, t=0.0)
    post, energies = H.make_accounting(box, sl, sp)
    sample = H.make_sampler(box, sl, s, sp, n_outer=int(cfg.get("diagnostics", {}).get("n_outer", 2)))
    fast = H.make_fast_limits(box, s, umax)
    fast2 = H.make_fast_limits(box, s, umax, pad=2)
    N6 = float(box.Ntot) ** 2
    wj, kp2j, pf = jnp.asarray(box.w), jnp.asarray(box.KP2), float(sl.p[mf])

    @jax.jit
    def ea_wf(zp_, zm_, gf_):
        return (jnp.sum(0.25 * wj * kp2j * (jnp.abs(zp_) ** 2 + jnp.abs(zm_) ** 2)) / N6,
                pf * jnp.sum(wj * jnp.abs(gf_) ** 2) / N6)

    dt = args.dt
    kw = dict(eta=sp.eta, v_A=sp.v_A, nu=sp.nu, hyper_r=sp.hyper_r, hyper_n=sp.hyper_n, scheme=sp.scheme,
              eta_z=sp.eta_z, hyper_rz=sp.hyper_rz, closure=sp.closure)
    EA_s, pW_s = (np.asarray(x) for x in energies(state.z_plus, state.z_minus, state.g))
    acc = dict(err_A=0.0, err_W=0.0, loss_A=0.0, inj_A=0.0, inj_g=0.0)
    acc_le, acc_ln, acc_errm = np.zeros(M + 1), np.zeros(M + 1), np.zeros(M + 1)

    def body(st):
        """The driver's loop body between two steps (limit_every = 1, no full limits, no sample)."""
        nonlocal EA_s, pW_s, acc_le, acc_ln, acc_errm
        V1, vp1 = (float(x) for x in fast(st.z_plus, st.z_minus))
        st = gandalf_step(st, dt, **kw)
        EA1, pW1, lA, le, ln = (np.asarray(x) for x in post(st.z_plus, st.z_minus, st.g, dt))
        acc["err_A"] += float(EA1 + lA - EA_s)
        errm = pW1 + le + ln - pW_s
        acc_errm += errm
        acc["err_W"] += float(errm.sum())
        acc["loss_A"] += float(lA)
        acc_le += le
        acc_ln += ln
        st = fo.apply(st, dt)
        EA2, wf2 = (float(x) for x in ea_wf(st.z_plus, st.z_minus, st.g[..., mf]))
        acc["inj_A"] += EA2 - float(EA1)
        acc["inj_g"] += wf2 - float(pW1[mf])
        EA_s = EA2
        pW_s = pW1.copy()
        pW_s[mf] = wf2
        return st

    print(f"N = {box.N}, M = {M}, backend {jax.default_backend()}, devices {jax.devices()}; cadences: full limits "
          f"every {every}, cheap limits every {fast_every}, samples every {s_every}", flush=True)
    t0 = time.perf_counter()
    st = body(state)
    jax.block_until_ready(st.z_plus)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(args.steps):
        st = body(st)
    jax.block_until_ready(st.z_plus)
    whole = (time.perf_counter() - t0) / args.steps

    n = args.steps
    parts = {
        "gandalf_step": per_call(lambda: gandalf_step(state, dt, **kw).z_plus, n),
        "post + transfer": per_call(lambda: [np.asarray(x) for x in post(state.z_plus, state.z_minus, state.g, dt)], n),
        "fo.apply": per_call(lambda: fo.apply(state, dt).g, n),
        "ea_wf + transfer": per_call(lambda: [float(x) for x in ea_wf(state.z_plus, state.z_minus, state.g[..., mf])], n),
        "cheap limits (pad 1) + transfer": per_call(lambda: [float(x) for x in fast(state.z_plus, state.z_minus)], n),
    }
    m = max(2, n // 10)
    occasional = {
        "full limits, host numpy (pad 2)": (per_call(lambda: H.dt_limits(box, state.z_plus, state.z_minus, s, umax), 2), every),
        "full limits, device (pad 2)": (per_call(lambda: [float(x) for x in fast2(state.z_plus, state.z_minus)], m), every),
        "sample": (per_call(lambda: sample(state.z_plus, state.z_minus, state.g, fo.F_g_last), m), s_every),
    }
    timer = parts["gandalf_step"] + parts["post + transfer"]
    print(f"first call of the loop body (compiles): {first:.2f} s")
    print(f"loop body as written: {whole:.4f} s/step   (the driver's timer covers about {timer:.4f})")
    for k, x in parts.items():
        print(f"  {k:36s} {x:.4f} s/call, every step")
    for k, (x, e) in occasional.items():
        print(f"  {k:36s} {x:.4f} s/call, every {e} steps: {x / e:.4f} s/step")
    est = whole + occasional["full limits, host numpy (pad 2)"][0] / every + occasional["sample"][0] / s_every
    print(f"estimated whole-run wall per step: {est:.4f} s, {est / timer:.2f} x the timed step")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(
            config=args.config, N=box.N, M=M, backend=jax.default_backend(), device=str(jax.devices()[0]),
            steps=n, dt=dt, loop_body=whole, timed_step=timer, first_call=first, parts=parts,
            occasional={k: dict(per_call=x, every=e, per_step=x / e) for k, (x, e) in occasional.items()},
            whole_run_estimate=est), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
