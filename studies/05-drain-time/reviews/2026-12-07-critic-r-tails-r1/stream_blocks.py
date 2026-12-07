"""Critic r1: streaming <gamma>_0-3 block standard error at other block counts (uses age_fit_blocks' block cutter)."""
import json, sys, importlib.util
from pathlib import Path
import numpy as np
ROOT = Path("/Users/anjor/repos/anjor/krmhd-research")
spec = importlib.util.spec_from_file_location("afb", ROOT / "studies/05-drain-time/code/age_fit_blocks.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
acc = M.P.load_config(str(ROOT / "paper/phase-velocity-slices/configs/h1_acceptance.yaml"))
for rid in M.RUNS[2:]:
    d = M.AM.load(rid, acc); meta = json.load(open(M.P.DATA / rid / f"{rid}.json"))
    width = float((acc.get("runs") or {}).get(rid, {}).get("window", meta["config"]["gates"]["steady_window"]))
    t, Eb = M.AM.green(d); mf = np.arange(1, d["M"] // 2 + 1)
    print(d["N"], "window", width)
    for nb in (2, 3, 4, 5, 6, 8):
        v = np.array([M.mean_gamma(t, Eb, q, mf)[0] for q in M.block_q(rid, width, nb)])
        print(f"  {nb} blocks: se {v.std(ddof=1)/np.sqrt(nb):.4f}  vals {np.round(v,4).tolist()}")
