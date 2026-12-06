"""Critic: why route B sits above A and A'; B's leave-2-out spread; sensitivity of A to eps."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import recompute as R  # noqa: E402

T, tags, n = R.T, np.array(R.tags), R.n
DA = np.array([R.D_at(s, 3.0, 0.1, "De") for s in T]); W00 = R.W00
D0 = np.array([s["De"][1] for s in T])            # first interval (0, 0.02]
D01 = np.array([R.D_at(s, 0.1, 0.1, "De") for s in T])
print("\n==== initial slope")
print(f"  mean D(first interval)/W0(0) = {np.mean(D0/W00):.4f} (1/T_ps = {1/R.TPS:.4f}; B-fit model 1/int S = {1/1.904:.4f})")
print(f"  sum D(first)/sum W0(0) = {D0.sum()/W00.sum():.4f};  mean D(first)/eps = {D0.mean()/R.EPS:.4f}")
print(f"  <g> with S(3) = sum D(3)/sum D(0+) : {-np.log(DA.sum()/D0.sum())/3:.4f};  mean of -ln(D_i(3)/D_i(0+))/3 : {np.mean(-np.log(DA/D0)/3):.4f}")
print(f"  <g> with S(3) = mean(D3/W0)/mean(D0/W0) (what B's shape carries, model-free): {-np.log(np.mean(DA/W00)/np.mean(D0/W00))/3:.4f}")
print(f"  route A with eps -> forced-run loss 0.30096: {-np.log(DA.mean()/0.30096)/3:.4f} (vs {-np.log(DA.mean()/R.EPS)/3:.4f})")
rng = np.random.default_rng(2)
full = R.fitB(R.Fs.mean(0))[0]
keep = ~np.isin(tags, [10, 15])
sh = []
for _ in range(150):
    drop = rng.choice(n, 2, replace=False)
    sh.append(R.fitB(np.delete(R.Fs, drop, 0).mean(0))[0] - full)
sh = np.array(sh)
print(f"  route B shift from dropping t010,t015: {R.fitB(R.Fs[keep].mean(0))[0]-full:+.4f}; random leave-2-out 95%: {np.percentile(sh,2.5):+.4f}..{np.percentile(sh,97.5):+.4f}")
