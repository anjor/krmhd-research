"""Start states and configs for 15 more forcing-off tails at 64^3 (the second pilot), from the snapshots of P1's s = 0
run that the first pilot left unused: t = 10, 15, 25, ..., 100 tau_A (snap_k at t = 5(k + 1)). Same set-up as
code/tail_states.py and code/make_tail_configs.py; labels pilot2-tail-n64-t<TTT>, Alfvenic seeds 20261205 + 6..20.
Writes data/tail_states/n64_t<TTT>.npz (git-ignored) and configs/pilot2_tail_n64_t<TTT>.yaml.
"""
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653"
STATES = ROOT / "studies/05-drain-time/data/tail_states"
CONF = ROOT / "studies/05-drain-time/configs"
BASE = ROOT / "paper/phase-velocity-slices/configs/forced_s0dt.yaml"
SNAPS = [1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 19]


def main() -> None:
    rst = np.load(SRC / "restart.npz")
    base = yaml.safe_load(BASE.read_text())
    base.pop("analysis", None)
    for j, k in enumerate(SNAPS):
        z = np.load(SRC / f"snap_{k:03d}.npz")
        t = float(z["t"]); tag = f"{round(t):03d}"
        np.savez(STATES / f"n64_t{tag}.npz", zp=z["zp"].astype(complex), zm=z["zm"].astype(complex),
                 g=z["g"].astype(complex), t=np.asarray(t), n=np.asarray(0), key_A=rst["key_A"], key_g=rst["key_g"])
        c = yaml.safe_load(yaml.safe_dump(base))
        seed = 20261205 + 6 + j
        c["label"] = f"pilot2-tail-n64-t{tag}"
        c["init"] = dict(type="file", path=f"studies/05-drain-time/data/tail_states/n64_t{tag}.npz",
                         keep_g=True, keep_time=False, keep_keys=False)
        c["forcing"]["density"]["eps"] = 0.0
        c["forcing"]["alfven"]["seed"] = seed
        c["time"].update(t_end=15.0, snapshot_every=15.0, restart_every=5.0)
        c["gates"]["steady_window"] = 15.0
        head = (f"# 05-drain-time 64^3 second pilot: a forcing-off tail of P1's s = 0 run (forced_s0dt.yaml), restarted "
                f"from its state at t = {round(t)} tau_A\n# with g kept and the density forcing off; the Alfvenic forcing "
                f"continues with seed {seed}. Written by code/pilot2.py.\n")
        (CONF / f"pilot2_tail_n64_t{tag}.yaml").write_text(head + yaml.safe_dump(c, sort_keys=False))
        print(tag, f"t = {t:.3f}")


if __name__ == "__main__":
    main()
