"""Fetch the time series (<run>.npz) and record (<run>.json) of runs on the gandalf-results volume, without their
snapshots or restart files, into a local folder (git-ignored data/).

For each volume folder given (e.g. 05-drain-time/tails-n128/t045), every run folder in it (P1_<label>_<stamp>) is
fetched to <dest>/<run folder>/.
Usage (from the repository root):
    uv run python studies/05-drain-time/code/fetch_runs.py <dest> <volume folder> [<volume folder> ...]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def ls(path: str) -> list[str]:
    out = subprocess.run(["uv", "run", "modal", "volume", "ls", "gandalf-results", path], capture_output=True,
                         text=True, check=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip().startswith(path.rstrip("/") + "/")]


def main() -> int:
    dest, folders = Path(sys.argv[1]), sys.argv[2:]
    bad = 0
    for folder in folders:
        runs = [p for p in ls(folder) if Path(p).name.startswith("P1_")]
        if not runs:
            print(f"{folder}: no run folder", flush=True)
            bad += 1
        for run in runs:
            name = Path(run).name
            (dest / name).mkdir(parents=True, exist_ok=True)
            for ext in ("npz", "json"):
                target = dest / name / f"{name}.{ext}"
                r = subprocess.run(["uv", "run", "modal", "volume", "get", "--force", "gandalf-results",
                                    f"{run}/{name}.{ext}", str(target)], capture_output=True, text=True)
                ok = r.returncode == 0 and target.exists()
                bad += not ok
                print(f"{run}/{name}.{ext}: {'ok' if ok else 'MISSING ' + r.stderr.strip()[-200:]}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
