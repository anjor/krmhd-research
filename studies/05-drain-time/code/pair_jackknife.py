"""Route A' of code/tail_sink.py with a jackknife over pairs of adjacent tails, for tails whose start states lie about
one correlation time of the scalar's content apart (5 tau_A at 64^3). Tails are ordered by start time (the t<TTT> tag
of the run name) and grouped in consecutive pairs; each pair is left out in turn.
Usage: uv run python studies/05-drain-time/code/pair_jackknife.py N eps T_ps T_ps_err run_dir [run_dir ...]
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tail_sink as TS  # noqa: E402


def main() -> None:
    N, eps, Tps, Tps_err = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    dirs = sorted((Path(p.rstrip("/")) for p in sys.argv[5:]), key=lambda p: int(re.search(r"-t(\d{3})_", p.name).group(1)))
    tails = [TS.series(d) for d in dirs]
    DA = np.array([TS.d_at(s, TS.A) for s in tails]); W00 = np.array([s["W0"][0] for s in tails])
    g = lambda d, w: -np.log(Tps * d.sum() / w.sum()) / TS.A
    groups = [list(range(i, min(i + 2, len(tails)))) for i in range(0, len(tails), 2)]
    jk = np.array([g(np.delete(DA, gr), np.delete(W00, gr)) for gr in groups])
    k = len(groups)
    se = float(np.sqrt((k - 1) / k * np.sum((jk - jk.mean()) ** 2)))
    loo = np.array([g(np.delete(DA, i), np.delete(W00, i)) for i in range(len(tails))])
    se1 = float(np.sqrt((len(tails) - 1) / len(tails) * np.sum((loo - loo.mean()) ** 2)))
    gs, gs_err, _ = TS.streaming(N)
    gA = g(DA, W00); e = float(np.hypot(se, Tps_err / Tps / TS.A))
    r = gA / gs; er = r * np.hypot(e / gA, gs_err / gs)
    print(f"{len(tails)} tails in {k} pairs; route A' <gamma> = {gA:.4f}; jackknife se: single {se1:.4f}, pairs {se:.4f}; "
          f"with T_ps {e:.4f}; r = {r:.3f} +- {er:.3f}")


if __name__ == "__main__":
    main()
