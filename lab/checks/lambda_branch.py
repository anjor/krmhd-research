#!/usr/bin/env python
"""Lambda preflight: does a run config set the Landau-coupling parameter Lambda on purpose, to a branch of its beta_i?

GANDALF's default Lambda is 1.0 (krmhd.config.PhysicsConfig, krmhd.physics), and Alfvenic checkpoints store
Lambda = 1. At Lambda = 1 the factor (1 - 1/Lambda) in the g_1 equation vanishes, g_0 stops driving g_1, and
W(m > 0) stays at zero without any error (lab/gotchas.md). Run this on a config before launching it.

It reads the `velocity:` block of a config in the format of paper/phase-velocity-slices/configs/ (M, Lambda, beta_i;
numbers may be expressions such as "sqrt5", parsed by p1lib.parse_number). With M > 0 it checks that:

1. Lambda is set in the config, not left to a default or to a checkpoint;
2. Lambda is not 1, and not in [0, 1), which GANDALF rejects;
3. Lambda equals one of the two branches Lambda^+- = -tau/Z + 1/beta_i +- [(1 + tau/Z)^2 + beta_i^-2]^(1/2)
   (Schekochihin et al. 2009, eq. 204) to a relative tolerance --rtol, with tau = T_i/T_e and Z from the config's
   velocity block or from --tau and --Z (default 1). At beta_i = tau = Z = 1, Lambda^+- = +-sqrt(5).

Limits the PI uses now (2026-12-04): rtol 1e-3, tau = Z = 1. --no-branch skips test 3 for a control that sets
Lambda apart from beta_i on purpose, such as P1's s = 0 run (beta_i = 1e-8 to switch off streaming, Lambda = sqrt5);
say so in the run's notes.

Usage, from the repository root:
    uv run python lab/checks/lambda_branch.py <config.yaml> [--tau 1] [--Z 1] [--rtol 1e-3] [--no-branch]

Prints PASS or FAIL and exits 1 on FAIL. A config without a Hermite sector (M = 0) passes.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper" / "phase-velocity-slices" / "scripts"))

import yaml  # noqa: E402
from p1lib import parse_number  # noqa: E402


def branches(beta_i: float, tau: float, Z: float) -> tuple[float, float]:
    """Lambda^+ and Lambda^- of S09 eq. (204) for ion beta beta_i, temperature ratio tau = T_i/T_e and charge Z."""
    root = math.sqrt((1.0 + tau / Z) ** 2 + beta_i ** -2)
    return -tau / Z + 1.0 / beta_i + root, -tau / Z + 1.0 / beta_i - root


def check(cfg: dict, tau: float, Z: float, rtol: float, branch: bool) -> list[tuple[bool, str]]:
    """One (pass, message) line per test."""
    vel = cfg.get("velocity")
    if not isinstance(vel, dict):
        return [(False, "no `velocity:` block: this check reads configs in the format of "
                        "paper/phase-velocity-slices/configs/")]
    M = int(parse_number(vel.get("M", 0)))
    if M == 0:
        return [(True, "M = 0: no Hermite sector, Lambda does not enter")]
    if "Lambda" not in vel:
        return [(False, f"M = {M} but the config does not set Lambda: GANDALF's default and Alfvenic checkpoints "
                        "give Lambda = 1")]
    lam = parse_number(vel["Lambda"])
    out = [(lam != 1.0 and not 0.0 <= lam < 1.0, f"Lambda = {lam:.6g} (must not be 1, nor in [0, 1))")]
    if branch:
        if "beta_i" not in vel:
            out.append((False, "beta_i not set in the velocity block: cannot check the branch"))
            return out
        beta = parse_number(vel["beta_i"])
        tau = parse_number(vel.get("tau", tau))
        Z = parse_number(vel.get("Z", Z))
        lp, lm = branches(beta, tau, Z)
        err = min(abs(lam - lp) / abs(lp), abs(lam - lm) / abs(lm))
        out.append((err < rtol, f"beta_i = {beta:g}, tau = {tau:g}, Z = {Z:g}: Lambda^+ = {lp:.6g}, "
                                f"Lambda^- = {lm:.6g}; relative distance to the nearer branch {err:.1e} "
                                f"(limit {rtol})"))
    else:
        out.append((True, "branch test skipped (--no-branch): a deliberate control"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--tau", type=float, default=1.0, help="T_i/T_e if the config does not set velocity.tau")
    ap.add_argument("--Z", type=float, default=1.0, help="ion charge if the config does not set velocity.Z")
    ap.add_argument("--rtol", type=float, default=1.0e-3)
    ap.add_argument("--no-branch", action="store_true", help="skip the branch test for a deliberate control")
    args = ap.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    lines = check(cfg, args.tau, args.Z, args.rtol, not args.no_branch)
    print(f"{args.config}:")
    for ok, text in lines:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    ok = all(x[0] for x in lines)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
