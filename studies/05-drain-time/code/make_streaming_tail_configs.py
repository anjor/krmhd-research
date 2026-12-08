"""Configs of the forcing-off tails of P1's beta_i = 0.3, M = 64 streaming runs (assignment of the check-in of
7 December (2); derivations/streaming-tails.md). Each is the streaming run's config restarted from one of its saved
states, written as a start state on the volume by code/tail_states_modal.py, with g kept, the density forcing off
(eps 0), the Alfvenic forcing continued with a seed of its own (the forcing keys are not kept), 4 tau_A of run, no
snapshots, and the gates on the whole run. The same form as the scalar tails (code/make_tail_configs_n.py).
  64^3:  paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml, run P1_forced-beta0p3-m64_20261018_144656,
         states at t = 20, 25, ..., 65 (after its 16 tau_A spin-up; snapshots every 5 tau_A).
  128^3: paper/phase-velocity-slices/configs/forced_beta0p3_n128.yaml, run P1_forced-beta0p3-n128_20261018_184515,
         states at t = 20, 30, ..., 60 (its only snapshots, every 10 tau_A).
  64^3, M = 192 (the nu/M control, check-in of 7 December (3), decision 1(c)):
         paper/phase-velocity-slices/configs/forced_beta0p3_m192.yaml, run P1_forced-beta0p3-m192_20261110_110132,
         states at t = 20, 30, ..., 60 (snapshots every 10 tau_A); the same flow seeds, eta and forcing as the M = 64
         run, with the hypercollisions taking 11% of the loss against 27%.
  64^3, M = 192, ten more (check-in of 7 December (4), decision 2(a)): the same config, from the states at
         t = 70, 75, ..., 115 of configs/fext_m192.yaml, which continues P1's M = 192 run from its final restart file
         (t = 66, with g, the time and the forcing keys kept, so the forcing goes on as if the run had) to t = 116,
         with a snapshot every 5 tau_A. This script writes that config too.
Writes studies/05-drain-time/configs/stail_<case>_t<TTT>.yaml, <case> = n64, n128, m192, m192x, and
configs/fext_m192.yaml.
Usage: uv run python studies/05-drain-time/code/make_streaming_tail_configs.py
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CFG = ROOT / "studies/05-drain-time/configs"
BASE = {"n64": "paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml",
        "n128": "paper/phase-velocity-slices/configs/forced_beta0p3_n128.yaml",
        "m192": "paper/phase-velocity-slices/configs/forced_beta0p3_m192.yaml",
        "m192x": "paper/phase-velocity-slices/configs/forced_beta0p3_m192.yaml"}
TIMES = {"n64": list(range(20, 66, 5)), "n128": list(range(20, 61, 10)), "m192": list(range(20, 61, 10)),
         "m192x": list(range(70, 116, 5))}
SEED0 = {"n64": 20261407, "n128": 20261507, "m192": 20261607, "m192x": 20261612}   # Alfvenic seeds: SEED0[case] + k for the k-th state
STATES = {"n64": "stail-states-n64/n64", "n128": "stail-states-n128/n128", "m192": "stail-states-m192/n64",
          "m192x": "stail-states-m192x/n64"}
EXT = dict(parent="/results/p1-mstar/beta0p3-m192/P1_forced-beta0p3-m192_20261110_110132/restart.npz",
           t_end=116.0, snapshot_every=5.0)       # the M = 192 run's extension (configs/fext_m192.yaml)
TAIL = 4.0                                          # tau_A, as the scalar tails (acceptance.yaml, age_sink_match)
HEADER = ("# 05-drain-time: a forcing-off tail of P1's {N}^3 beta_i = 0.3, M = {M} streaming run ({base}),\n"
          "# restarted from its state at t = {t} tau_A (code/tail_states_modal.py, on the volume) with g kept and the "
          "density\n# forcing off; the Alfvenic forcing continues with seed {seed}. Written by "
          "code/make_streaming_tail_configs.py.\n")


def write_extension() -> None:
    """configs/fext_m192.yaml: P1's 64^3 M = 192 config, continued from its run's final restart file (t = 66) with g,
    the time and the forcing PRNG keys kept, to t = 116, with a snapshot every 5 tau_A; the gate window is its own
    50 tau_A, t = 66..116. Nothing else changes."""
    base_path = BASE["m192"]
    c = yaml.safe_load((ROOT / base_path).read_text())
    c["label"] = "fext-m192"
    c["init"] = dict(type="file", path=EXT["parent"], keep_g=True, keep_time=True, keep_keys=True)
    c["time"].update(t_end=EXT["t_end"], snapshot_every=EXT["snapshot_every"])
    c.pop("analysis", None)
    path = CFG / "fext_m192.yaml"
    path.write_text(f"# 05-drain-time: P1's 64^3 beta_i = 0.3, M = 192 run ({base_path}) continued from its final restart\n"
                    f"# file (t = 66) to t = {EXT['t_end']:g}, with g, the time and the forcing keys kept, and a snapshot every "
                    f"{EXT['snapshot_every']:g} tau_A\n# (start states for ten more forcing-off tails; check-in of 7 December "
                    "(4), decision 2(a)). Written by\n# code/make_streaming_tail_configs.py.\n"
                    + yaml.safe_dump(c, sort_keys=False))
    print(path.relative_to(ROOT))


def main() -> None:
    write_extension()
    for case, base_path in BASE.items():
        base = yaml.safe_load((ROOT / base_path).read_text())
        N, M = base["box"]["N"], base["velocity"]["M"]
        for k, t in enumerate(TIMES[case]):
            c = yaml.safe_load(yaml.safe_dump(base))
            c["label"] = f"stail-{case}-t{t:03d}"
            c["init"] = dict(type="file", path=f"/results/05-drain-time/{STATES[case]}_t{t:03d}.npz",
                             keep_g=True, keep_time=False, keep_keys=False)
            c["forcing"]["density"]["eps"] = 0.0
            c["forcing"]["alfven"]["seed"] = SEED0[case] + k
            c["time"].update(t_end=TAIL, snapshot_every=TAIL, restart_every=1.0)
            c["gates"]["steady_window"] = TAIL
            c.pop("analysis", None)
            path = CFG / f"stail_{case}_t{t:03d}.yaml"
            path.write_text(HEADER.format(N=N, M=M, t=t, base=base_path, seed=SEED0[case] + k)
                            + yaml.safe_dump(c, sort_keys=False))
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
