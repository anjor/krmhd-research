#!/usr/bin/env python
"""Check that run_forced_turbulence.py gives the same run as the driver at a reference commit, after a change meant
to make it faster without changing what it computes.

Runs the reference driver (its scripts folder taken from git at REF) and the working copy's driver on the same small
configs, from rest, and compares every float array of the two runs' .npz (time series, accumulators, spectra, the
time steps) and of the two runs' final restart.npz (the fields z+-, g and the forcing keys) to RTOL relative.  The
configs are P1's s = 0 config (forced_s0dt.yaml) at 32^3, M = 2, density forcing on, to t = 0.3 with dt_max 0.05 so
that the time-step limits set the step (about 26 steps), full limits every 4 steps, cheap limits every step, samples
every 3 steps: once with dt_rule bound
(the controls and tails at 128^3 and 256^3) and once with dt_rule exact (the 64^3 runs).  A third case is a
forcing-off tail: the bound case's end state (its restart.npz) continued with g kept, the density forcing off and the
Alfvenic forcing reseeded, as the study's tails run.  A change that moves work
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
# per-m ratios and hypercollisional losses, compared only for the moments that hold more than LIVE of the free
# energy: at s ~ 1e-4, g_2 holds ~1e-15 of it, so its parallel wavenumbers (ratios of two round-off-sized numbers)
# and its hypercollisional loss are round-off, and a change of round-off elsewhere moves them by ~1e-9 of themselves
PER_M = ("ts__kz2", "ts__kfa2", "ts__Dnu", "ts__acc_loss_nu")
LIVE = 1e-12
SCRIPTS = "paper/phase-velocity-slices/scripts"


def make_config(path: Path, rule: str, tail_from: Path | None = None) -> None:
    """forced_s0dt.yaml at 32^3 from rest to t = 0.3, dt_max 0.05, with the given dt_rule; with tail_from, a
    forcing-off tail from that restart file instead."""
    s = (HERE.parent / "configs" / "forced_s0dt.yaml").read_text()
    s = re.sub(r"\nlabel: [^\n]*\n", f"\nlabel: equiv-{rule}{'-tail' if tail_from else ''}\n", s, count=1)
    s = s.replace("\n  N: 64\n", "\n  N: 32\n", 1)
    i, j = s.index("\ninit:"), s.index("\ntime:")
    init = (f"\ninit:\n  type: file\n  path: {tail_from}\n  keep_g: true\n  keep_time: false\n  keep_keys: false\n"
            if tail_from else "\ninit:\n  type: rest\n")
    s = s[:i] + init + s[j:]
    if tail_from:
        k = s.index("\n  density:")
        s = s[:k] + re.sub(r"\n    eps: [0-9.]+", "\n    eps: 0.0", s[k:], count=1)
        s, m = re.subn(r"(\n  alfven:(?:\n    [^\n]*)*?\n    seed: )\d+", r"\g<1>777", s, count=1)
        assert m == 1
    for pat, rep in [(r"  t_end: [0-9.]+", "  t_end: 0.3"), (r"  dt_max: [0-9.e-]+", "  dt_max: 0.05"),
                     (r"  dt_rule: \w+", f"  dt_rule: {rule}"),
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
        out = {k: z[k] for k in z.files}
    with np.load(d / "restart.npz") as z:
        out.update({f"restart__{k}": np.asarray(z[k], dtype=float) if z[k].dtype.kind in "ui" else z[k]
                    for k in z.files})
    return out


def compare(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[list[tuple[str, str]], float]:
    """Keys missing from one run, or float arrays that differ in shape or by more than RTOL relative to their scale;
    and the largest relative difference of any float array."""
    bad = [(k, "missing") for k in sorted(set(a) ^ set(b))]
    worst = 0.0
    pw = np.abs(a["ts__pWm"]).max(axis=0)
    live = pw > LIVE * pw.max()
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if x.dtype.kind not in "fc":
            continue
        if x.shape != y.shape:
            bad.append((k, f"shape {x.shape} vs {y.shape}"))
            continue
        if k in PER_M and x.shape[-1] == live.size:
            x, y = x[..., live], y[..., live]
        fx = np.isfinite(x)
        if not np.array_equal(fx, np.isfinite(y)):
            bad.append((k, "non-finite entries differ"))
            continue
        if not fx.any():
            continue
        scale = max(float(np.abs(x[fx]).max()), 1e-300)
        d = float(np.abs(x[fx] - y[fx]).max()) / scale
        worst = max(worst, d) if d == d else float("nan")
        if not d <= RTOL:
            bad.append((k, f"max |difference| / max |value| = {d:.2e}"))
    return bad, worst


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
    for rule in ("bound", "exact", "tail"):
        cfg = tmp / f"equiv_{rule}.yaml"
        if rule == "tail":
            make_config(cfg, "bound", tail_from=next((tmp / "ref_bound").glob("*/restart.npz")))
        else:
            make_config(cfg, rule)
        a = run(ref_root / SCRIPTS / "run_forced_turbulence.py", cfg, tmp / f"ref_{rule}")
        b = run(HERE / "run_forced_turbulence.py", cfg, tmp / f"new_{rule}")
        bad, worst = compare(a, b)
        steps = int(np.sum(a.get("ts__acc_steps", np.zeros(1))))
        if bad:
            failed += 1
            print(f"FAIL case {rule}: {len(bad)} array(s) differ from the driver at {args.ref}")
            for k, why in bad[:12]:
                print(f"    {k}: {why}")
        else:
            print(f"PASS case {rule}: {len(a)} arrays of {steps} steps agree with the driver at {args.ref} "
                  f"to {RTOL:g} (largest relative difference {worst:.1e})")
    print(f"(scratch folder {tmp})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
