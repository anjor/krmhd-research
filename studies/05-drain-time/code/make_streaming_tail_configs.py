"""Configs of the forcing-off tails of P1's beta_i = 0.3, M = 64 streaming runs (assignment of the check-in of
7 December (2); derivations/streaming-tails.md). Each is the streaming run's config restarted from one of its saved
states, written as a start state on the volume by code/tail_states_modal.py, with g kept, the density forcing off
(eps 0), the Alfvenic forcing continued with a seed of its own (the forcing keys are not kept), 4 tau_A of run, no
snapshots, and the gates on the whole run. The same form as the scalar tails (code/make_tail_configs_n.py).
  64^3:  paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml, run P1_forced-beta0p3-m64_20261018_144656,
         states at t = 20, 25, ..., 65 (after its 16 tau_A spin-up; snapshots every 5 tau_A).
  128^3: paper/phase-velocity-slices/configs/forced_beta0p3_n128.yaml, run P1_forced-beta0p3-n128_20261018_184515,
         states at t = 20, 30, ..., 60 (its only snapshots, every 10 tau_A).
Writes studies/05-drain-time/configs/stail_n<N>_t<TTT>.yaml.
Usage: uv run python studies/05-drain-time/code/make_streaming_tail_configs.py
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CFG = ROOT / "studies/05-drain-time/configs"
BASE = {64: "paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml",
        128: "paper/phase-velocity-slices/configs/forced_beta0p3_n128.yaml"}
TIMES = {64: list(range(20, 66, 5)), 128: list(range(20, 61, 10))}
SEED0 = {64: 20261407, 128: 20261507}               # Alfvenic seeds: SEED0[N] + k for the k-th start state
TAIL = 4.0                                          # tau_A, as the scalar tails (acceptance.yaml, age_sink_match)
HEADER = ("# 05-drain-time: a forcing-off tail of P1's {N}^3 beta_i = 0.3, M = 64 streaming run ({base}),\n"
          "# restarted from its state at t = {t} tau_A (code/tail_states_modal.py, on the volume) with g kept and the "
          "density\n# forcing off; the Alfvenic forcing continues with seed {seed}. Written by "
          "code/make_streaming_tail_configs.py.\n")


def main() -> None:
    for N, base_path in BASE.items():
        base = yaml.safe_load((ROOT / base_path).read_text())
        for k, t in enumerate(TIMES[N]):
            c = yaml.safe_load(yaml.safe_dump(base))
            c["label"] = f"stail-n{N}-t{t:03d}"
            c["init"] = dict(type="file", path=f"/results/05-drain-time/stail-states-n{N}/n{N}_t{t:03d}.npz",
                             keep_g=True, keep_time=False, keep_keys=False)
            c["forcing"]["density"]["eps"] = 0.0
            c["forcing"]["alfven"]["seed"] = SEED0[N] + k
            c["time"].update(t_end=TAIL, snapshot_every=TAIL, restart_every=1.0)
            c["gates"]["steady_window"] = TAIL
            c.pop("analysis", None)
            path = CFG / f"stail_n{N}_t{t:03d}.yaml"
            path.write_text(HEADER.format(N=N, t=t, base=base_path, seed=SEED0[N] + k)
                            + yaml.safe_dump(c, sort_keys=False))
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
