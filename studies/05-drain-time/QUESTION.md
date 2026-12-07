# Does the perpendicular cascade remove the Hermite free energy as it removes a passive scalar of the same age, as the dissipation wavenumber grows, and what limits do T and T_ps approach?

## Why it matters

P1's model has the perpendicular cascade remove free energy from every Hermite moment as it would remove a passive scalar, in a time T = c_T τ_nl (`paper/phase-velocity-slices/ARGUMENT.md`). At β_i = 0.3, with η normalised to the grid, T/τ_nl grows from 13.2 at 64³ to 24.6 at 256³ as the dissipation wavenumber k_d moves from 10 k₁ to 55 k₁. P1 leaves the limit open between two branches (`sections/08-discussion.tex`): the dissipation range of the runs makes the sink artificially fast and T levels off, or the cascade of the free energy has no dissipative anomaly and T keeps growing. A passive scalar at Schmidt number 1 in a rough flow does have a dissipative anomaly (`lab/known-results.md`). If the streaming moments are removed as such a scalar is, their sink inherits the scalar's limit.

At 64³ the sink depends on the age of the free energy, the same function of age at every β_i, and that function predicts the residence time T_ps of a passive scalar in the same flow (P1, §5.5). T and T_ps are not the same measure. T is a median over 2 ≤ m ≤ 16, which samples free energy of fixed ages, 0.5–1.4 τ_A at β_i = 0.3, at every N. T_ps averages over all ages. Their ratio therefore moves with N whenever the sink's age profile does, even when both share one sink (`derivations/age-window.py`; referee, `reviews/2026-12-05-referee-reposed-premise-r1.md`). The comparison has to be made age by age.

In ideal KRMHD the two sinks are equal at each age. Frozen flux makes the streaming operator fixed in the flow's Lagrangian labels, so streaming changes only the phase of each field-aligned component of the injected free energy and not its perpendicular structure at a given age. This is the picture of Lithwick & Goldreich (2001, §2.4), in which fields that travel along the field lines are mixed across the field as a passive scalar is. The test therefore probes three things: the breaking of frozen flux by the hyper-resistivity, which acts where the sink does; the weighting by field-aligned wavenumber κ across the fitted range of m; and the model's map from m to age (referee, `reviews/2026-12-05-referee-age-test-r1.md`).

## What would change our mind

P1 treats the sink as a passive-scalar cascade at every resolution. At 128³ and 256³, s = 0 controls started from the end states of the β_i = 0.3 runs measure the scalar's survival S(ϑ) by age directly: with the scalar's forcing switched off, its free energy decays as W₀(τ)/W₀(0) = ∫_τ S / ∫ S. If the scalar's sink by age differs from the γ(ϑ) of the streaming moments over the ages both cover, 0–3 τ_A, by more than their combined errors at some N, the streaming moments are not removed as a passive scalar there (`acceptance.yaml`, term `age_sink_match`). At 64³ and 96³, where the streaming runs constrain γ(ϑ), the T_ps it predicts is also compared with the measured T_ps.

The 64³–256³ series of T does not determine its limit: it sets no upper bound and does not show that a limit exists (`reviews/2026-12-05-critic-crossover-r2.md`). A point past 256³ is a separate decision.

## What the study produces

For P1's revision: T_ps at 128³ and 256³; the scalar's sink by age at each N against the streaming moments' γ(ϑ); and what the 64³–256³ series says about the limit of T. A 512³ control follows as a decision, with its measured cost.
