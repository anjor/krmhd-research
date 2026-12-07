"""Whole-run cost a step of P1's driver from its printed progress lines ("step N ... wall W s"): the wall clock between
the prints at the first and the last multiple of recompute_every past it, over the steps between them. That leaves
out compile and start-up and holds a whole number of full-limit calls. The printed wall clock is in whole seconds,
so the error is about 1 s over the window.
Usage: uv run python code/timing_from_log.py <recompute_every> <log> [<log> ...]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


def cost(log: Path, every: int) -> tuple[int, int, float, float]:
    """(first step, last step, s a step, its error from the 1 s print resolution)."""
    pts = [(int(m.group(1)), int(m.group(2)))
           for m in re.finditer(r"step +(\d+) .*?wall (\d+) s", log.read_text())]
    pts = [(n, w) for n, w in pts if n % every == 0]
    (n0, w0), (n1, w1) = pts[0], pts[-1]
    return n0, n1, (w1 - w0) / (n1 - n0), 1.0 / (n1 - n0)


def main() -> None:
    every = int(sys.argv[1])
    for f in sys.argv[2:]:
        n0, n1, c, e = cost(Path(f), every)
        print(f"{Path(f).name}: steps {n0}-{n1}: {c:.4f} +- {e:.4f} s a step")


if __name__ == "__main__":
    main()
