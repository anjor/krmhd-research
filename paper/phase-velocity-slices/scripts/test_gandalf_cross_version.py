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
  printed for scale: R = (16/15) d(A0h, A0), the Richardson estimate of v0.8.1's time-stepping error over the run.
The cases: P1's s = 0 config (forced_s0dt.yaml, M = 2), dt_rule bound, from rest; a forcing-off tail from that
run's end state (density forcing off, Alfvenic forcing reseeded), as study 05's tails; the same tail with the
Alfvenic forcing off and the density forcing on; and a streaming case, beta_i = 0.3, M = 8, from rest.

Usage (from the repository root; the repository's environment is v0.8.1):
    uv venv <dir> --python 3.12
    uv pip install --python <dir>/bin/python "gandalf-krmhd @ git+https://github.com/anjor/gandalf.git@v0.9.2" \\
        "jax==0.9.1" "jaxlib==0.9.1" "numpy==2.4.3" pyyaml h5py matplotlib scipy sympy
    uv run python paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py --new-python <dir>/bin/python
Exits with status 1 on failure.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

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


def run(python: str, cfg: Path, base: Path) -> tuple[dict[str, np.ndarray], Path, str]:
    """Run the driver under the given interpreter; the final fields, the restart file, and GANDALF's version."""
    base.mkdir(parents=True)
    p = subprocess.run([python, str(DRIVER), str(cfg), "--base", str(base)], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"{python} {DRIVER.name} failed on {cfg.name}:\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}")
    d = next(x for x in base.iterdir() if x.is_dir())
    with np.load(d / "restart.npz") as z:
        fields = {k: np.asarray(z[k]) for k in FIELDS}
    ver = subprocess.run([python, "-c", "import importlib.metadata as m; print(m.version('gandalf-krmhd'))"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return fields, d / "restart.npz", ver


def rel(p: dict[str, np.ndarray], q: dict[str, np.ndarray], k: str) -> float:
    """||p_k - q_k|| / ||q_k||."""
    n = float(np.linalg.norm(q[k]))
    return float(np.linalg.norm(p[k] - q[k])) / max(n, 1e-300)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new-python", required=True, help="interpreter of an environment with GANDALF v0.9.2")
    ap.add_argument("--old-python", default=sys.executable, help="interpreter with GANDALF v0.8.1 (default: this one)")
    ap.add_argument("--cases", nargs="+", default=[c[0] for c in CASES], help="cases to run (tails need bound)")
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
        A, a_end, va = run(args.old_python, cfg, tmp / f"old_{name}")
        B, _, vb = run(args.new_python, cfg, tmp / f"new_{name}")
        if name == "bound":
            bound_end = a_end
        free, freeh = tmp / f"{name}-free.yaml", tmp / f"{name}-free-half.yaml"
        build(free, f"{name}-free", a_end, changes, subs if not tail else [], forcing_off=True)
        build(freeh, f"{name}-free-half", a_end, changes, subs if not tail else [], forcing_off=True, half=True)
        A0, _, _ = run(args.old_python, free, tmp / f"old_{name}-free")
        A0h, _, _ = run(args.old_python, freeh, tmp / f"old_{name}-free-half")
        B0, _, _ = run(args.new_python, free, tmp / f"new_{name}-free")
        rows, ok = [], True
        for k in FIELDS:
            R = 16 / 15 * rel(A0h, A0, k)
            dB, dB0 = rel(B, A, k), rel(B0, A0, k)
            good = dB <= RTOL and dB0 <= RTOL
            ok &= good
            rows.append(f"{k}: forced {dB:.1e}, unforced {dB0:.1e} (time-stepping error {R:.1e})"
                        + ("" if good else "  <- over"))
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} case {name} (GANDALF {vb} against {va}, limit {RTOL:g}): " + "; ".join(rows))
    print(f"(scratch folder {tmp})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
