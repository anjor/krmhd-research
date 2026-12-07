#!/usr/bin/env python
"""Check that run_forced_turbulence.py gives the same run on GANDALF v0.9.2 as on v0.8.1, to within the time-stepping
error, before the 512^3 runs move to v0.9.2 (check-in of 7 December 2026 (2), decision 4(a), studies/05-drain-time).

v0.9.0 rewrote lawson_rk4 to advance the Hermite moments in the eigenbasis of the streaming matrix, the
phase-velocity slices (GANDALF #195). #195 states that it is the same scheme, with results equal to v0.8.1 to
round-off and z+- bitwise equal. So the two versions must agree to RTOL = 1e-9, as test_driver_equivalence.py
requires of a change that only moves round-off. For scale, the check also measures v0.8.1's time-stepping error
without the forcing (the forcing draws fresh white noise at each step, so a forced run at dt/2 is a different
realisation, not a refinement of the run at dt) and prints it beside the difference.

For each case, at 32^3 to t = 0.3 (as test_driver_equivalence.py):
  A  = v0.8.1, the case as configured (forcing on);       B  = v0.9.2, the same config (the same draws);
  A0 = v0.8.1, from A's end state with all forcing off;  A0h = the same at half the time step (dt_max, safety and
       safety_alfven halved);                             B0 = v0.9.2, the same config as A0.
For each final field X (z+, z-, g), with d(P, Q) = ||P_X - Q_X|| / ||Q_X|| (2-norm over all entries):
  PASS when d(B, A) <= RTOL and d(B0, A0) <= RTOL;
  printed for scale: R = 2 d(A0h, A0), the Richardson estimate of v0.8.1's time-stepping error over the run at first
  order, the order the scheme shows with P1's hyper-resistivity (1.06-1.23; without dissipation it is second order:
  code reviewer, studies/05-drain-time/reviews/2026-12-07-code-reviewer-gandalf-v092-r1.md).
  FAIL also when the two environments are not GANDALF --old-version and --new-version (0.8.1 and 0.9.2).
The cases: P1's s = 0 config (forced_s0dt.yaml, M = 2), dt_rule bound, from rest; a forcing-off tail from that
run's end state (density forcing off, Alfvenic forcing reseeded), as study 05's tails; the same tail with the
Alfvenic forcing off and the density forcing on; and a streaming case, beta_i = 0.3, M = 8, from rest.
With --m64-state, also P1's 64^3 beta_i = 0.3, M = 64 run (forced_beta0p3_m64.yaml: Lambda = 6.22, the
hypercollisions at M = 64, dt_rule exact) for 10 steps from one of its saved states, so that g is filled to large m,
and two variants of its v0.9.2 run that take the paths a 512^3 step takes on a GPU: the in-place slice step
(krmhd.hermite.HERMITE_IN_PLACE_ENTRIES = 0) and the chunked batched inverse FFT of GANDALF #219
(krmhd.spectral.IRFFTN_MAX_ENTRIES = 2 N^3). Each variant must agree with v0.8.1's forced run to RTOL, and must be
seen to take its path: a probe counts the steps GANDALF advances in place (krmhd's advance_in_place returning True)
and records the largest batch handed to jnp.fft.irfftn, in the plain v0.9.2 run and in each variant. The in-place
variant needs a nonzero count where the plain run has none; the chunked one a largest batch of 2 or less where the
plain run's is larger.
--m64-state is a snapshot of that run with zp, zm, g and t, e.g.
paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/snap_003.npz; the forcing keys are taken
from the restart.npz beside it.

Usage (from the repository root; the repository's environment is v0.8.1):
    uv venv <dir> --python 3.12
    uv pip install --python <dir>/bin/python "gandalf-krmhd @ git+https://github.com/anjor/gandalf.git@v0.9.2" \\
        "jax==0.9.1" "jaxlib==0.9.1" "numpy==2.4.3" pyyaml h5py matplotlib scipy sympy
    uv run python paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py --new-python <dir>/bin/python \
        [--m64-state <snapshot.npz>]
Exits with status 1 on failure.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_driver_equivalence import make_config  # noqa: E402

DRIVER = HERE / "run_forced_turbulence.py"
RTOL = 1e-9
FIELDS = ("zp", "zm", "g")
# (name, from the bound case's end state, changes: (section, pattern, replacement) as in make_config, then
# whole-text substitutions)
CASES = [
    ("bound", False, [], []),
    ("tail", True, [], []),
    ("tail-alfven-off", True, [("alfven", r"\n    eps: [0-9.]+", "\n    eps: 0.0"),
                               ("density", r"\n    eps: [0-9.]+", "\n    eps: 0.3")], []),
    ("streaming", False, [], [(r"\n  M: 2\n", "\n  M: 8\n"), (r"\n  beta_i: [0-9.e-]+\n", "\n  beta_i: 0.3\n"),
                              (r"\n  Lambda: \w+\n", '\n  Lambda: "-1 + 10/3 + sqrt(4 + 100/9)"\n'),
                              (r"\n  nu: [0-9.]+\n", '\n  nu: "30*sqrt(0.3)"\n')]),
]
M64_CONFIG = HERE.parent / "configs" / "forced_beta0p3_m64.yaml"
M64_VARIANTS = [("in-place", "import krmhd.hermite as KH; KH.HERMITE_IN_PLACE_ENTRIES = 0"),
                ("fft-chunk", "import krmhd.spectral as KS; KS.IRFFTN_MAX_ENTRIES = 2 * 64**3")]


def build_m64(path: Path, state: Path, forcing_off: bool = False, half: bool = False) -> None:
    """P1's 64^3 M = 64 config from the given start state, 10 steps (t = 0.012 at about 844 steps a tau_A)."""
    c = yaml.safe_load(M64_CONFIG.read_text())
    c["label"] = "xver-m64" + ("-free" if forcing_off else "") + ("-half" if half else "")
    c["init"] = dict(type="file", path=str(state), keep_g=True, keep_time=False, keep_keys=True)
    c.pop("analysis", None)
    c["time"].update(t_end=0.012, sample_every=1, print_every=5, recompute_every=4, snapshot_every=1.0,
                     restart_every=1.0)
    c["gates"]["steady_window"] = 0.012
    if forcing_off:
        c["forcing"]["alfven"]["eps"] = 0.0
        c["forcing"]["density"]["eps"] = 0.0
    if half:
        for key in ("dt_max", "safety", "safety_alfven"):
            c["time"][key] = float(c["time"][key]) / 2
    path.write_text(yaml.safe_dump(c, sort_keys=False))


def build(path: Path, name: str, tail_from: Path | None, changes: list, subs: list, forcing_off: bool = False,
          half: bool = False) -> None:
    """The case's config; forcing_off sets both forcings' eps to 0; half halves dt_max, safety and safety_alfven."""
    make_config(path, "bound", tail_from=tail_from, label=name, changes=changes)
    s = path.read_text()
    for pat, rep in subs:
        s, k = re.subn(pat, rep, s, count=1)
        assert k == 1, pat
    if forcing_off:
        s, k = re.subn(r"(\n  (?:alfven|density):\n(?:    [^\n]*\n)*?    eps: )[0-9.]+", r"\g<1>0.0", s)
        assert k == 2, k
    if half:
        for key in ("dt_max", "safety", "safety_alfven"):
            m = re.search(rf"\n  {key}: ([0-9.e-]+)", s)
            assert m, key
            s = s[:m.start(1)] + repr(float(m.group(1)) / 2) + s[m.end(1):]
    path.write_text(s)


PROBE = '''import json, runpy, sys
import numpy as np
import jax.numpy as jnp
import krmhd.physics as KP
import krmhd.timestepping as KT
exec(sys.argv[1])
seen = {"in_place": 0, "irfftn_max_batch": 0}
_advance_in_place, _irfftn = KT.advance_in_place, jnp.fft.irfftn
def advance_in_place(g):
    r = _advance_in_place(g)
    seen["in_place"] += bool(r)
    return r
def irfftn(a, s=None, axes=None, norm=None):
    n = len(axes) if axes is not None else a.ndim
    seen["irfftn_max_batch"] = max(seen["irfftn_max_batch"], int(np.prod(a.shape[:a.ndim - n])))
    return _irfftn(a, s=s, axes=axes, norm=norm)
KT.advance_in_place = KP.advance_in_place = advance_in_place
jnp.fft.irfftn = irfftn
sys.argv = sys.argv[2:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    print("PATHS " + json.dumps(seen))
'''


def run(python: str, cfg: Path, base: Path, prelude: str | None = None) -> tuple[dict[str, np.ndarray], Path, str, dict]:
    """Run the driver under the given interpreter; the final fields, the restart file, GANDALF's version, and (with
    prelude, Python statements that set GANDALF's module constants before the run; "" for none) the paths the probe
    saw, else {}."""
    base.mkdir(parents=True)
    cmd = [python, str(DRIVER), str(cfg), "--base", str(base)]
    if prelude is not None:
        probe = base / "probe.py"
        probe.write_text(PROBE)
        cmd = [python, str(probe), prelude] + cmd[1:]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"{python} {DRIVER.name} failed on {cfg.name}:\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}")
    d = next(x for x in base.iterdir() if x.is_dir())
    with np.load(d / "restart.npz") as z:
        fields = {k: np.asarray(z[k]) for k in FIELDS}
    ver = subprocess.run([python, "-c", "import importlib.metadata as m; print(m.version('gandalf-krmhd'))"],
                         capture_output=True, text=True, check=True).stdout.strip()
    paths = {}
    if prelude is not None:
        line = [x for x in p.stdout.splitlines() if x.startswith("PATHS ")]
        assert line, "the probe printed nothing"
        paths = json.loads(line[-1][6:])
    return fields, d / "restart.npz", ver, paths


def wrong_versions(args: argparse.Namespace, va: str, vb: str) -> str:
    """A marker when the environments are not the GANDALF versions the check compares, else ""."""
    if (va, vb) == (args.old_version, args.new_version):
        return ""
    return f"  <- versions {va} and {vb}, expected {args.old_version} and {args.new_version}"


def rel(p: dict[str, np.ndarray], q: dict[str, np.ndarray], k: str) -> float:
    """||p_k - q_k|| / ||q_k||."""
    n = float(np.linalg.norm(q[k]))
    return float(np.linalg.norm(p[k] - q[k])) / max(n, 1e-300)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new-python", required=True, help="interpreter of an environment with GANDALF v0.9.2")
    ap.add_argument("--old-python", default=sys.executable, help="interpreter with GANDALF v0.8.1 (default: this one)")
    ap.add_argument("--cases", nargs="+", default=[c[0] for c in CASES], help="cases to run (tails need bound)")
    ap.add_argument("--old-version", default="0.8.1", help="GANDALF version the old interpreter must have")
    ap.add_argument("--new-version", default="0.9.2", help="GANDALF version the new interpreter must have")
    ap.add_argument("--m64-state", type=Path, help="a snapshot of P1's 64^3 M = 64 run, for the M = 64 cases")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="gandalf_xver_"))
    failed = 0
    bound_end: Path | None = None
    for name, tail, changes, subs in CASES:
        if name not in args.cases:
            continue
        start = bound_end if tail else None
        cfg = tmp / f"{name}.yaml"
        build(cfg, name, start, changes, subs)
        A, a_end, va, _ = run(args.old_python, cfg, tmp / f"old_{name}")
        B, _, vb, _ = run(args.new_python, cfg, tmp / f"new_{name}")
        if name == "bound":
            bound_end = a_end
        free, freeh = tmp / f"{name}-free.yaml", tmp / f"{name}-free-half.yaml"
        build(free, f"{name}-free", a_end, changes, subs if not tail else [], forcing_off=True)
        build(freeh, f"{name}-free-half", a_end, changes, subs if not tail else [], forcing_off=True, half=True)
        A0, _, _, _ = run(args.old_python, free, tmp / f"old_{name}-free")
        A0h, _, _, _ = run(args.old_python, freeh, tmp / f"old_{name}-free-half")
        B0, _, _, _ = run(args.new_python, free, tmp / f"new_{name}-free")
        rows, ok = [], (va, vb) == (args.old_version, args.new_version)
        for k in FIELDS:
            R = 2 * rel(A0h, A0, k)
            dB, dB0 = rel(B, A, k), rel(B0, A0, k)
            good = dB <= RTOL and dB0 <= RTOL
            ok &= good
            rows.append(f"{k}: forced {dB:.1e}, unforced {dB0:.1e} (time-stepping error {R:.1e})"
                        + ("" if good else "  <- over"))
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} case {name} (GANDALF {vb} against {va}, limit {RTOL:g}): " + "; ".join(rows)
              + wrong_versions(args, va, vb))
    if args.m64_state:
        failed += m64_cases(args, tmp)
    print(f"(scratch folder {tmp})")
    return 1 if failed else 0


def m64_cases(args: argparse.Namespace, tmp: Path) -> int:
    """The M = 64 case and its two v0.9.2 variants; the number of failed cases."""
    snap = args.m64_state.resolve()
    state = tmp / "m64_state.npz"
    with np.load(snap) as z, np.load(snap.parent / "restart.npz") as r:
        np.savez(state, zp=z["zp"].astype(complex), zm=z["zm"].astype(complex), g=z["g"].astype(complex),
                 t=np.asarray(z["t"]), n=np.asarray(0), key_A=r["key_A"], key_g=r["key_g"])
    cfg, free, freeh = tmp / "m64.yaml", tmp / "m64-free.yaml", tmp / "m64-free-half.yaml"
    build_m64(cfg, state)
    build_m64(free, state, forcing_off=True)
    build_m64(freeh, state, forcing_off=True, half=True)
    A, _, va, _ = run(args.old_python, cfg, tmp / "old_m64")
    B, _, vb, plain = run(args.new_python, cfg, tmp / "new_m64", prelude="")
    A0, _, _, _ = run(args.old_python, free, tmp / "old_m64-free")
    A0h, _, _, _ = run(args.old_python, freeh, tmp / "old_m64-free-half")
    B0, _, _, _ = run(args.new_python, free, tmp / "new_m64-free")
    failed = 0
    rows, ok = [], (va, vb) == (args.old_version, args.new_version)
    for k in FIELDS:
        R, dB, dB0 = 2 * rel(A0h, A0, k), rel(B, A, k), rel(B0, A0, k)
        good = dB <= RTOL and dB0 <= RTOL
        ok &= good
        rows.append(f"{k}: forced {dB:.1e}, unforced {dB0:.1e} (time-stepping error {R:.1e})" + ("" if good else "  <- over"))
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'} case m64 (64^3, M = 64, Lambda = 6.22, dt_rule exact, from {snap.name}; "
          f"GANDALF {vb} against {va}, limit {RTOL:g}): " + "; ".join(rows) + wrong_versions(args, va, vb))
    print(f"  plain v{vb} run: {plain['in_place']} in-place decisions, largest inverse-FFT batch "
          f"{plain['irfftn_max_batch']}")
    for label, prelude in M64_VARIANTS:
        Bv, _, vv, seen = run(args.new_python, cfg, tmp / f"new_m64-{label}", prelude=prelude)
        d = {k: rel(Bv, A, k) for k in FIELDS}
        took = (seen["in_place"] > 0 and plain["in_place"] == 0 if label == "in-place" else
                seen["irfftn_max_batch"] <= 2 < plain["irfftn_max_batch"])
        ok = vv == args.new_version and took and all(x <= RTOL for x in d.values())
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} case m64-{label} (GANDALF {vv}, {prelude.split('; ')[1]}, against "
              f"v{va}'s forced run): " + "; ".join(f"{k} {x:.1e}" for k, x in d.items())
              + f"; {seen['in_place']} in-place decisions, largest inverse-FFT batch {seen['irfftn_max_batch']}"
              + ("" if took else "  <- path not taken") + wrong_versions(args, args.old_version, vv))
    return failed


if __name__ == "__main__":
    sys.exit(main())
