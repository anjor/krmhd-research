#!/usr/bin/env python
"""Check that run_forced_turbulence.py gives the same run as the driver at a reference commit, after a change meant
to make it faster without changing what it computes.

Runs the reference driver (its scripts folder taken from git at REF) and the working copy's driver on the same small
configs, from rest, and compares every float array of the two runs' .npz (time series, accumulators, spectra, the
time steps) to RTOL relative.  The configs are P1's s = 0 config (forced_s0dt.yaml) at 32^3, M = 2, density forcing
on, 40 steps, full limits every 4 steps, cheap limits every step, samples every 3 steps: once with dt_rule bound
(the controls and tails at 128^3 and 256^3) and once with dt_rule exact (the 64^3 runs).  A change that moves work
between the host and the device may change round-off, so RTOL is 1e-9 rather than 0; any change of a term, a
coefficient or a time step shows at order one.  Exits with status 1 on failure.

Usage (from the repository root):
    uv run python paper/phase-velocity-slices/scripts/test_driver_equivalence.py [--ref <commit>] [--git <repo>]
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
REPO = HERE.parent.parent.parent
REF = "1f7de0e"                       # main before the per-step overhead change
RTOL = 1e-9
SCRIPTS = "paper/phase-velocity-slices/scripts"


def make_config(path: Path, rule: str) -> None:
    """forced_s0dt.yaml at 32^3 from rest, 40 steps of 5e-3 at most, with the given dt_rule."""
    s = (HERE.parent / "configs" / "forced_s0dt.yaml").read_text()
    s = re.sub(r"\nlabel: [^\n]*\n", f"\nlabel: equiv-{rule}\n", s, count=1)
    s = s.replace("\n  N: 64\n", "\n  N: 32\n", 1)
    i, j = s.index("\ninit:"), s.index("\ntime:")
    s = s[:i] + "\ninit:\n  type: rest\n" + s[j:]
    for pat, rep in [(r"  t_end: [0-9.]+", "  t_end: 0.2"), (r"  dt_rule: \w+", f"  dt_rule: {rule}"),
                     (r"  recompute_every: \d+", "  recompute_every: 4"), (r"  limit_every: \d+", "  limit_every: 1"),
                     (r"  sample_every: \d+", "  sample_every: 3"), (r"  print_every: \d+", "  print_every: 10"),
                     (r"  snapshot_every: [0-9.]+", "  snapshot_every: 0.1"),
                     (r"  restart_every: [0-9.]+", "  restart_every: 0.1")]:
        s, k = re.subn(pat, rep, s, count=1)
        assert k == 1, pat
    path.write_text(s)


def run(script: Path, cfg: Path, base: Path) -> dict[str, np.ndarray]:
    base.mkdir(parents=True)
    p = subprocess.run([sys.executable, str(script), str(cfg), "--base", str(base)], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"{script} failed on {cfg.name}:\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}")
    d = next(x for x in base.iterdir() if x.is_dir())
    with np.load(d / f"{d.name}.npz") as z:
        return {k: z[k] for k in z.files}


def compare(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> list[tuple[str, str]]:
    """Keys missing from one run, or float arrays that differ in shape or by more than RTOL relative to their scale."""
    bad = [(k, "missing") for k in sorted(set(a) ^ set(b))]
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if x.dtype.kind not in "fc":
            continue
        if x.shape != y.shape:
            bad.append((k, f"shape {x.shape} vs {y.shape}"))
            continue
        fx = np.isfinite(x)
        if not np.array_equal(fx, np.isfinite(y)):
            bad.append((k, "non-finite entries differ"))
            continue
        if not fx.any():
            continue
        scale = max(float(np.abs(x[fx]).max()), 1e-300)
        d = float(np.abs(x[fx] - y[fx]).max()) / scale
        if not d <= RTOL:
            bad.append((k, f"max |difference| / max |value| = {d:.2e}"))
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--git", default=str(REPO), help="the repository that holds --ref (default: this one)")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="driver_equiv_"))
    ref_root = tmp / "ref"
    ref_root.mkdir()
    arch = subprocess.run(["git", "-C", args.git, "archive", args.ref, SCRIPTS, "paper/phase-velocity-slices/configs"],
                          capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(ref_root)], input=arch, check=True)
    failed = 0
    for rule in ("bound", "exact"):
        cfg = tmp / f"equiv_{rule}.yaml"
        make_config(cfg, rule)
        a = run(ref_root / SCRIPTS / "run_forced_turbulence.py", cfg, tmp / f"ref_{rule}")
        b = run(HERE / "run_forced_turbulence.py", cfg, tmp / f"new_{rule}")
        bad = compare(a, b)
        steps = int(np.sum(a.get("ts__acc_steps", np.zeros(1))))
        if bad:
            failed += 1
            print(f"FAIL dt_rule {rule}: {len(bad)} array(s) differ from the driver at {args.ref}")
            for k, why in bad[:12]:
                print(f"    {k}: {why}")
        else:
            print(f"PASS dt_rule {rule}: {len(a)} arrays of {steps} steps agree with the driver at {args.ref} "
                  f"to {RTOL:g}")
    print(f"(scratch folder {tmp})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
