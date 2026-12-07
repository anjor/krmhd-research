"""Run code/profile_driver.py on a deployed GANDALF app's GPU (its run_script_gpu function) and print its output.

The JSON goes to the results volume under <subdir>/profile.json; fetch it with
    uv run modal volume get gandalf-results <subdir>/profile.json <local path>
Usage (from the repository root):
    uv run python studies/05-drain-time/code/modal_profile.py <app> <config> <subdir> [--steps K] [--script path]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "paper/phase-velocity-slices/scripts"))
from modal_chain import pack  # noqa: E402


def main() -> int:
    import modal
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("app")
    ap.add_argument("config")
    ap.add_argument("subdir")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--script", default="studies/05-drain-time/code/profile_driver.py")
    args = ap.parse_args()
    data = pack(["paper/phase-velocity-slices/scripts", args.script, args.config])
    cmd = [args.config, "--steps", str(args.steps), "--out", "{output_dir}/profile.json"]
    env = {"JAX_PLATFORMS": "cuda", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.95"}
    fn = modal.Function.from_name(args.app, "run_script_gpu")
    res = fn.remote(data, args.script, cmd, args.subdir, 600.0, env)
    if isinstance(res, dict):
        for k in ("stdout", "stderr"):
            if res.get(k):
                print(f"--- {k}\n{res[k][-6000:]}")
        print({k: v for k, v in res.items() if k not in ("stdout", "stderr")})
    else:
        print(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
