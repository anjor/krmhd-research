"""Configs that time P1's driver over a short stretch of a real run, for the whole-run cost per step (check-in of
6 December, decision 3(a)).

128^3 and 256^3: the passive-scalar control (configs/control_s0_n<N>.yaml) continued from its own end state (the
restart.npz of its run on the volume) with g and the forcing keys kept, for 0.5 tau_A, printing every 100 steps, with
no snapshot or restart inside the stretch. 512^3: the smoke test configs/smoke_n512_s0_bound.yaml run to t = 0.1
(about 500 steps) instead of 0.02, printing every 50 steps.
Writes studies/05-drain-time/configs/timing_n<N>.yaml.
Usage: uv run python studies/05-drain-time/code/make_timing_configs.py
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CFG = ROOT / "studies/05-drain-time/configs"
END = {128: "/results/05-drain-time/control-s0-n128/P1_control-s0-n128_20261206_005703/restart.npz",
       256: "/results/05-drain-time/control-s0-n256/P1_control-s0-n256_20261206_005701/restart.npz"}
HEADER = ("# 05-drain-time: timing of P1's driver over a short stretch of a real run (code/make_timing_configs.py). "
          "Not a production run.\n")


def main() -> None:
    for N, path in END.items():
        c = yaml.safe_load((CFG / f"control_s0_n{N}.yaml").read_text())
        c["label"] = f"timing-n{N}"
        c["init"] = dict(type="file", path=path, keep_g=True, keep_time=False, keep_keys=True)
        c["time"].update(t_end=0.5, print_every=100, snapshot_every=10.0, restart_every=10.0)
        c["gates"]["steady_window"] = 0.5
        c.pop("analysis", None)
        out = CFG / f"timing_n{N}.yaml"
        out.write_text(HEADER + yaml.safe_dump(c, sort_keys=False))
        print(out.relative_to(ROOT))
    c = yaml.safe_load((CFG / "smoke_n512_s0_bound.yaml").read_text())
    c["label"] = "timing-n512"
    c["time"].update(t_end=0.1, print_every=50)
    out = CFG / "timing_n512.yaml"
    out.write_text(HEADER + yaml.safe_dump(c, sort_keys=False))
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
