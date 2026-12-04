# Compute

| Resource | Use it for | Launch | Fetch | Cost per hour |
|---|---|---|---|---|
| Laptop (Apple M1 Pro) | tests, derivation scripts, runs up to 64³ that take a few hours, analysis of runs up to 128³ | `uv run python <driver> <config>`, e.g. `paper/phase-velocity-slices/scripts/run_forced_turbulence.py` | none: output goes to the folder's `data/` | none |
| eight, a spare MacBook (Apple M3) | long CPU runs at 64³; P1's β_i = 1 pilot took 15 h | ssh in, then the same `uv run python <driver> <config>` in its clone | rsync the run folder back | none |
| Modal GPUs: A100 40 GB and 80 GB, H100, H200, B200 | production runs from 64³ to 256³; runs past 24 h are chained | `uv run python paper/phase-velocity-slices/scripts/modal_chain.py <config> --subdir <dir> --app <deployment>` | `modal volume get gandalf-results <dir>/<run ID>` | A100 40 GB ≈ $2.10–2.20, A100 80 GB ≈ $2.50–2.70, H100 ≈ $3.95–4.30, H200 ≈ $4.54–5.00, B200 ≈ $6.25–7.50 |
| Modal CPU | analyses of large runs next to their data on the volume | `uv run python paper/phase-velocity-slices/scripts/modal_analysis.py --app <deployment> --subdir <dir> --fetch <pattern> --to <folder> -- <analysis script> /results/<path>` | `--fetch` downloads the small outputs | small |
| Slurm GPU cluster (RTX 3090, 24 GB) | runs the PI has cleared for it. Its rules are in `lab/access.local.md`; read them before any action on it. | `infrastructure/slurm/submit.sh <config>`, after `--setup` once | `infrastructure/slurm/fetch.sh --follow 10` | none; `infrastructure/slurm/limits.conf` allows one job at a time |

- **Access.** Host names, user names and the site settings are in `lab/access.local.md`, which is git-ignored and exists only on the PI's laptop. A cloud session reaches none of these machines: eight and the cluster need the laptop's keys, and Modal needs its login.
- **Modal deployments.** These are GANDALF's `modal_app.py`, deployed from a GANDALF clone at the pinned release: `gandalf-krmhd` (A100), `gandalf-krmhd-a100-80gb`, `gandalf-krmhd-h100`, `gandalf-krmhd-h200`, `gandalf-krmhd-b200` and `gandalf-krmhd-b200-cu13`. The deployment fixes the GPU type and memory; `modal_chain.py` gives the command. Study 02 used its own app, `infrastructure/modal_app.py`.
- **Modal prices** are Modal's list prices, billed per second. On 2026-12-04 two versions of modal.com/pricing gave different rates, so check before a large run.
- **Laptop disk.** The disk is nearly full: about 19 GB was free in October 2026, and a 256³ snapshot is about 4.4 GB. Analyse 256³ runs on Modal and download only the small outputs.
- **GPU memory.** JAX takes 75% of the GPU memory by default, and a 256³ run needs about 81 GiB. On a GPU with less than about 110 GB, set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`.
- **Cluster runs.** The run code and the config must be committed before `submit.sh` sends them, so the commit identifies what ran (`infrastructure/slurm/README.md`).
- **Run output.** On the laptop and eight, output goes to the git-ignored `data/` folders. On Modal it goes to the `gandalf-results` volume, and on the cluster to its scratch space, which `fetch.sh` copies back.
