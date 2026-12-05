"""Configs of the forcing-off tails at 64^3: P1's s = 0 config (forced_s0dt.yaml) restarted from each start state of
code/tail_states.py, with g kept, the density forcing off (eps 0), the Alfvenic forcing on with a seed of its own,
and 15 tau_A of run. Writes studies/05-drain-time/configs/pilot_tail_n64_t<TTT>.yaml.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "paper/phase-velocity-slices/configs/forced_s0dt.yaml"
OUT = ROOT / "studies/05-drain-time/configs"
STATES = {"020": 1, "040": 2, "060": 3, "080": 4, "103": 5}
HEADER = ("# 05-drain-time 64^3 pilot: a forcing-off tail of P1's s = 0 run (paper/phase-velocity-slices/configs/"
          "forced_s0dt.yaml),\n# restarted from its state at t = {t} tau_A (code/tail_states.py) with g kept and the "
          "density forcing off;\n# the Alfvenic forcing continues with seed {seed}. Written by code/make_tail_configs.py.\n")


def main() -> None:
    base = yaml.safe_load(BASE.read_text())
    base.pop("analysis", None)
    for tag, k in STATES.items():
        c = yaml.safe_load(yaml.safe_dump(base))
        c["label"] = f"pilot-tail-n64-t{tag}"
        c["init"] = dict(type="file", path=f"studies/05-drain-time/data/tail_states/n64_t{tag}.npz",
                         keep_g=True, keep_time=False, keep_keys=False)
        c["forcing"]["density"]["eps"] = 0.0
        c["forcing"]["alfven"]["seed"] = 20261205 + k
        c["time"].update(t_end=15.0, snapshot_every=15.0, restart_every=5.0)
        c["gates"]["steady_window"] = 15.0
        path = OUT / f"pilot_tail_n64_t{tag}.yaml"
        path.write_text(HEADER.format(t=int(tag), seed=20261205 + k) + yaml.safe_dump(c, sort_keys=False))
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
