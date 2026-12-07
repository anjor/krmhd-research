"""Configs of the forcing-off tails at 128^3 and 256^3 (check-in of 6 December, decision 1(a): 10 tails of 4 tau_A per
control). Each is the control's config (configs/control_s0_n<N>.yaml) restarted from a start state written by
code/tail_states_modal.py on the volume (the control's snapshots at t = 45, 50, ..., 90 tau_A, inside its 50 tau_A
window), with g kept, the density forcing off (eps 0), the Alfvenic forcing continued with a seed of its own (the
forcing keys are not kept), 4 tau_A of run, no snapshots, and the gates on the whole run.
Writes studies/05-drain-time/configs/tail_n<N>_t<TTT>.yaml.
Usage: uv run python studies/05-drain-time/code/make_tail_configs_n.py
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CFG = ROOT / "studies/05-drain-time/configs"
TIMES = list(range(45, 91, 5))                     # start states: the control's snapshots in its window
SEED0 = {128: 20261207, 256: 20261307}             # Alfvenic seeds: SEED0[N] + k for the k-th start state
TAIL = 4.0                                         # tau_A (acceptance.yaml, age_sink_match.tail_length)
HEADER = ("# 05-drain-time: a forcing-off tail of the {N}^3 passive-scalar control (configs/control_s0_n{N}.yaml), "
          "restarted from\n# its state at t = {t} tau_A (code/tail_states_modal.py, on the volume) with g kept and "
          "the density forcing off;\n# the Alfvenic forcing continues with seed {seed}. Written by "
          "code/make_tail_configs_n.py.\n")


def main() -> None:
    for N in (128, 256):
        base = yaml.safe_load((CFG / f"control_s0_n{N}.yaml").read_text())
        for k, t in enumerate(TIMES):
            c = yaml.safe_load(yaml.safe_dump(base))
            c["label"] = f"tail-n{N}-t{t:03d}"
            c["init"] = dict(type="file", path=f"/results/05-drain-time/tail-states-n{N}/n{N}_t{t:03d}.npz",
                             keep_g=True, keep_time=False, keep_keys=False)
            c["forcing"]["density"]["eps"] = 0.0
            c["forcing"]["alfven"]["seed"] = SEED0[N] + k
            c["time"].update(t_end=TAIL, snapshot_every=TAIL, restart_every=1.0)
            c["gates"]["steady_window"] = TAIL
            c.pop("analysis", None)
            path = CFG / f"tail_n{N}_t{t:03d}.yaml"
            path.write_text(HEADER.format(N=N, t=t, seed=SEED0[N] + k) + yaml.safe_dump(c, sort_keys=False))
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
