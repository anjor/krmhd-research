"""Run P1's driver once on a deployed GANDALF app's GPU (its run_script_gpu function), from a chosen copy of the
paper's scripts folder, and print the log's tail; for short runs that need no chaining, such as timings of a branch.

The packed project holds paper/phase-velocity-slices/scripts from --root (default this repository; give a worktree
to run a branch's driver) and the config from this repository. Output goes to the volume under <subdir>.
Usage (from the repository root):
    uv run python studies/05-drain-time/code/modal_once.py <app> <config> <subdir> [--root <checkout>]
"""
from __future__ import annotations

import argparse
import io
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = "paper/phase-velocity-slices/scripts"


def pack(root: Path, config: str) -> bytes:
    """Gzipped tarball in the layout GANDALF's run_script unpacks: the scripts folder from root, the config from REPO."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in sorted((root / SCRIPTS).rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                tar.add(f, arcname=f.relative_to(root).as_posix(), recursive=False)
        tar.add(REPO / config, arcname=config, recursive=False)
    return buf.getvalue()


def main() -> int:
    import modal
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("app")
    ap.add_argument("config")
    ap.add_argument("subdir")
    ap.add_argument("--root", default=str(REPO))
    args = ap.parse_args()
    data = pack(Path(args.root), args.config)
    cmd = [args.config, "--base", "{output_dir}"]
    env = {"JAX_PLATFORMS": "cuda", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.95"}
    fn = modal.Function.from_name(args.app, "run_script_gpu")
    res = fn.remote(data, f"{SCRIPTS}/run_forced_turbulence.py", cmd, args.subdir, 600.0, env)
    print(res.get("log_tail") or res.get("traceback") or "", flush=True)
    print({k: v for k, v in res.items() if k not in ("log_tail", "traceback")}, flush=True)
    return 0 if res.get("returncode") == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
