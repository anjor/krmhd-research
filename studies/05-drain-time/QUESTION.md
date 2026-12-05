# Does T, the time the perpendicular cascade takes to drain the Hermite free energy, follow the residence time T_ps of a passive scalar in the same turbulence as the dissipation wavenumber grows, and what limits do T and T_ps approach?

## Why it matters

P1's model has the perpendicular cascade remove free energy from every Hermite moment in one time T, as it would remove a passive scalar, with T = c_T τ_nl (`paper/phase-velocity-slices/ARGUMENT.md`). At β_i = 0.3, with η normalised to the grid, T/τ_nl grows from 13.2 at 64³ to 24.6 at 256³ as the dissipation wavenumber k_d moves from 10 k₁ to 55 k₁. P1 leaves the limit open between two branches (`sections/08-discussion.tex`). In the first, the dissipation range of the runs makes the sink artificially fast, and T levels off. In the second, the cascade of the free energy has no dissipative anomaly, and T keeps growing. A passive scalar at Schmidt number 1 in a rough flow does have a dissipative anomaly. Its normalised dissipation approaches the limit as A(1 + √(1 + (B/R_λ)²)), with B ≈ 31 (Donzis, Sreenivasan & Yeung 2005, eq. (3.1)). At 64³, T is 0.96 ± 0.03 of the residence time T_ps of P1's s = 0 control. If T keeps tracking T_ps as k_d grows, the growth of T is the scalar's approach to its anomaly, P1's first branch holds, and the crossover form gives the limit. If T/T_ps drifts, the growth lies in what the scalar lacks: slices with u ≠ 0, the (1 − 1/Λ) coupling, echoes or collisions. Then the limit of T stays open.

## What would change our mind

P1 treats the sink as a passive-scalar cascade at every resolution. The s = 0 controls at 128³ and 256³, started from the end states of the β_i = 0.3 runs, test that. If T/T_ps stays within two combined standard errors of its 64³ value at both N, the test supports it; a larger departure at 256³ refutes it there (`acceptance.yaml`, term `T_tracks_Tps`). The crossover form fitted to T_ps(N) and T(N) places the series against the crossover. That fit maps R_λ onto k_d^{2/3}, an assumption for r = 2 hyper-diffusion that the fit itself has to bear out.

## What the study produces

For P1's revision: T_ps at 128³ and 256³, T/T_ps from 64³ to 256³ with errors, the crossover fits to T(N) and T_ps(N) with T_∞/τ_nl and its error, and which branch of P1's discussion the runs favour. A 512³ control follows as a decision, with its measured cost.
