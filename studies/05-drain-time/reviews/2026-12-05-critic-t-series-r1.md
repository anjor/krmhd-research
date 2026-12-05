# Critic: T(N) and m_*(N) at β_i = 0.3, round 1 of 2

## Request

Round 1 of 2. Are the numbers the two scripts print, T, τ_nl, c_T = T/τ_nl and m_* for four runs, what the definitions in the steps file give from the runs' raw time series? Do the two fitted forms of T/τ_nl against N, and their predictions at N = 512, follow from those numbers and the stated errors?

- Steps: `studies/05-drain-time/derivations/t-series.md`.
- Route 1: `studies/05-drain-time/derivations/t-series-check.py`. Route 2: `studies/05-drain-time/derivations/t-series-route2.py`. Run both from the repository root with `uv run python <script>`.
- Raw data: `paper/phase-velocity-slices/data/<run ID>/<run ID>.npz` and `.json` for the four run IDs in the steps file (git-ignored, present on this machine). The block errors of T/τ_nl used in step 8 are in `paper/phase-velocity-slices/data/h1_resolution_n.json` (`0.3` → `T_of_N` → `sigma`).
- The dissipation operator the steps rely on: `.venv/lib/python3.13/site-packages/krmhd/timestepping.py`, around lines 420–430 and 595–610.
- Your folder for scripts: `studies/05-drain-time/reviews/2026-12-05-critic-t-series-r1/`.

Return VERDICT SUPPORTED, REFUTED or INCONCLUSIVE, with the numbers you recomputed.
