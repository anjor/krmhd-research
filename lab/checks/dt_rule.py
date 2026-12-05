#!/usr/bin/env python
"""dt-rule preflight: does a run config ask for the exact slice-radius time step on a grid where it faults?

P1's run script (paper/phase-velocity-slices/scripts/run_forced_turbulence.py) sets the time-step limit of the
explicit slice advection by `time.dt_rule`. `bound` uses k_perp,max max|v| and needs no linear algebra. `exact`
computes the spectral radius of the advection operator by Lanczos (scipy eigsh, in p1lib.advection_operator_norm,
through h1lib.exact_slice_radius), on the host, over vectors of N^3 entries. At 512^3 that call segfaults with no
Python traceback, at the first recompute of the limit (runs 05_smoke-n512-* and 05_diag-n512-*, journal of
studies/05-drain-time, 5 December 2026). 256^3 runs. The suspected cause, not verified, is 32-bit indexing in
ARPACK: eigsh's default basis of 20 Lanczos vectors holds 20 N^3 = 2.7e9 elements at 512^3, past 2^31.

It reads `box.N` and `time.dt_rule` from a config in the format of paper/phase-velocity-slices/configs/. A config
without `dt_rule` gets the run script's default, `bound`. It fails when dt_rule is `exact` and N >= --fail-at.

Limits the PI uses now (2026-12-05): fail at N >= 512, the smallest grid seen to fault. The fix is `dt_rule: bound`,
which tightens the slice limit by about 1.75x at 256^3 (lab/gotchas.md).

Usage, from the repository root:
    uv run python lab/checks/dt_rule.py <config.yaml> [--fail-at 512]

Prints PASS or FAIL and exits 1 on FAIL.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


def verdict(cfg: dict, fail_at: int) -> tuple[bool, str]:
    """Whether a config's time-step rule is safe on its grid, and why.

    cfg: the parsed run config; box.N is the grid size per direction, time.dt_rule is "bound" or "exact".
    fail_at: the smallest N at which the exact rule is taken to fault.
    """
    N = int(cfg["box"]["N"])
    rule = str((cfg.get("time") or {}).get("dt_rule", "bound"))
    if rule == "exact" and N >= fail_at:
        return False, f"dt_rule exact at N = {N} >= {fail_at}: ARPACK faults there; use dt_rule: bound"
    return True, f"dt_rule {rule} at N = {N}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--fail-at", type=int, default=512)
    args = ap.parse_args()
    ok, why = verdict(yaml.safe_load(args.config.read_text()), args.fail_at)
    print(f"{'PASS' if ok else 'FAIL'}: {args.config}: {why}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
