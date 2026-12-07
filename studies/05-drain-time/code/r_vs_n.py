"""Figure: r = <gamma_scalar>/<gamma_streaming> over ages 0-3 tau_A at each N, route A', with its 95% interval under
age_sink_match (t quantile at blocks - 1 degrees of freedom), for blocks of one tail and for wider blocks, read from
the tail_sink.json files that code/tail_sink.py writes. r = 1 is the null: the scalar removed at each age as the
streaming moments are.
Usage (from the study folder): uv run python code/r_vs_n.py runs/r_vs_n
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SOURCES = {64: ("runs/pilot-tails-n64-20-b1", "runs/pilot-tails-n64-20"),
           128: ("runs/tails-n128", "runs/tails-n128-b2"),
           256: ("runs/tails-n256", "runs/tails-n256-b2")}


def interval(path: str) -> tuple[float, float, float, int]:
    """(r, low, high, tails per block) of route A' in a tail_sink.json."""
    d = json.loads((Path(path) / "tail_sink.json").read_text())
    v = d["routes"]["A'"]
    lo, hi = v["verdict"]["interval"]
    return v["r"], lo, hi, int(d["block"])


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"text.usetex": True, "font.size": 10, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
    rows = []
    for k, (N, (narrow, wide)) in enumerate(SOURCES.items()):
        for j, (path, col) in enumerate(((narrow, "C0"), (wide, "C1"))):
            r, lo, hi, b = interval(path)
            x = k + (j - 0.5) * 0.18
            ax.errorbar([x], [r], yerr=[[r - lo], [hi - r]], fmt="o", color=col, ms=4, capsize=2,
                        label=(r"blocks of one tail" if j == 0 else r"wider blocks") if k == 0 else None)
            rows.append(f"{N}^3 blocks of {b}: r = {r:.3f}, 95% {lo:.3f}-{hi:.3f}")
    ax.set_xticks(range(len(SOURCES)), [f"${N}^3$" for N in SOURCES])
    ax.set_xlabel(r"grid")
    ax.set_ylabel(r"$r = \langle\gamma_{\rm scalar}\rangle / \langle\gamma_{\rm streaming}\rangle$")
    ax.set_ylim(0.6, 1.45)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"r_vs_n.{ext}", dpi=200)
    (out / "r_vs_n.txt").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
