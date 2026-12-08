# Claims C1–C3 and P1

This note says where the study's three accepted claims bear on P1 (`paper/phase-velocity-slices`, as of commit 1bb8e4d), whether P1 states them as the claims do, and what I would change for its revision. Each change is a suggestion for you to take or leave. I have changed no file of P1. Line numbers are those of the files at that commit.

## In short

- **C1** (the scalar's residence time T_ps at 64³, 128³ and 256³) is already in P1 as result 9 and in §7.5, with the same numbers. Two small gaps: the s = 0 runs are in `tab:checks` but not in `tab:runs`, and P1 gives no upper bracket on the errors.
- **C2** (the ratio r, which rests on P1's map from m to age) is already in P1 as result 10, §7.5, the scorecard and the introduction, with the numbers for neighbouring tails grouped. ARGUMENT.md contradicts itself on its errors.
- **C3** (the same ratio measured without the map, r_dir) is not in P1. It bears on six places: it removes the dependence on the map that §7.5, result 10 and the scorecard state; it tests the map's γ(ϑ) directly at 64³ and 128³; it narrows the list of causes in §7.5; it brings the prior work that the C3 referee named; and it needs the hypercollisions' share of the loss, which P1 does not give at β_i = 0.3. This stretch's update to C3, from 15 tails at M = 192, resolves no dependence of the 64³ result on the closure: |Δ| ≲ 0.06 in ⟨γ⊥⟩ at 95%. The update is not yet accepted (below).

## C1: the scalar's residence time

C1: T_ps = 2.04 ± 0.06 τ_A at 64³ (t = 3–103), 2.64 ± 0.11 at 128³ and 3.17 ± 0.15 at 256³ (t = 40–90); the rise with N is what the grid-tied hyper-diffusion forces, and three points do not show a limit.

Where P1 states it:
- `sections/07-simulations.tex:197` (the 64³ run, 2.04 ± 0.06, blocks 1.92–2.15) and `:199` (2.64 ± 0.11 and 3.17 ± 0.15; "The set-up fixes the sign of this rise"; about half of the 128³ → 256³ rise lies in the forcing shells; "Three resolutions do not show whether the residence time has a limit").
- ARGUMENT.md results 7 ([A5]) and 9 ([A6]).
- `sections/D-methods.tex:57–61` (`tab:checks`, the three s = 0 rows) and footnote f at `:66` (the windows).

These match C1, number for number and in reading.

Suggestions:
1. The s = 0 runs are not in `tab:runs` (`sections/07-simulations.tex:36–60`), whose caption reads "forced runs at χ ≈ 1". Either add three rows, or say in the caption that it lists the streaming runs and point to `tab:checks` for the s = 0 runs. (This is the item on the front page: "the s = 0 run has no row in tab:runs".)
2. Optional: C1 gives an upper bracket on the errors, from an autocorrelation estimate on W₀ alone, of 0.16, 0.15 and 0.22 τ_A, and notes that ±0.06 at 64³ is the low end (the two halves of its window give 1.94 and 2.13). P1 quotes only the central errors. One clause in `:199` would cover it, if you want the reader to have it.

## C2: the ratio by age, through P1's map from m to age

C2: over ages 0–3 τ_A, r = ⟨γ_scalar⟩/⟨γ_streaming⟩ = 0.956 ± 0.048, 1.060 ± 0.081 and 1.050 ± 0.085 at 64³, 128³ and 256³, with blocks of one tail. With blocks of four tails at 64³ and two at 128³ and 256³, the 95% bounds are 0.18, 0.33 and 0.29. Each interval contains 1. It is a bound on |r − 1| whatever its cause, conditional on the map from m to age, and not a finding of equality.

Where P1 states it:
- `sections/07-simulations.tex:201`, with the grouped errors: 0.96 ± 0.05, 1.06 ± 0.10, 1.05 ± 0.09; bounds 18%, 33%, 29%; the trend +0.10 ± 0.11; the sensitivity to the map's age scale (0.13 for 25%); the list of causes it does not separate; "In ideal KRMHD they need not be".
- The scorecard row at `:18`, the introduction at `sections/01-intro.tex:22` ("allows a difference of up to a third"), the discussion at `sections/08-discussion.tex:12`, and ARGUMENT.md results 10 and [A7].

These match C2. P1 quotes the grouped errors, the more conservative choice, and C2 gives both.

Suggestion:
3. ARGUMENT.md is inconsistent with itself. [A7] (line 16) gives 1.06 ± 0.10 and 1.05 ± 0.09, as the paper does, but result 10 itself (line 50) still reads 1.06 ± 0.08 and 1.05 ± 0.08. Line 50 should take the [A7] values.

## C3: the ratio measured directly, without the map

C3: over ages 0–3 τ_A, from forcing-off tails of the β_i = 0.3 streaming runs themselves, r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ = 0.962 ± 0.040 at 64³ with M = 64 (95% 0.873–1.052), 0.976 ± 0.052 at 64³ with M = 192 (0.866–1.087; 15 tails, this stretch's update, not yet accepted), and 1.026 ± 0.069 at 128³ (0.833–1.218). Each interval contains 1. The 64³ M = 64 case bounds |r_dir − 1| at the size of the departure the setup referee expects, about 0.1–0.15. The M = 192 case does so only with its 15 tails pooled over two windows that disagree; with the error scaled by that disagreement its bound is about 0.24. It is not a finding of equality. P1 has none of this.

Where it bears, and what I would change:

4. **The dependence on the map** (`sections/07-simulations.tex:201`, "The comparison rests on the model's map from m to age"; the scorecard row at `:18`; ARGUMENT.md result 10, "it rests on the model's map from m to age"). At 64³ and 128³ C3 takes that dependence away: the streaming side is measured from the streaming runs' own tails. I would add a short paragraph after the sensitivity sentence in `:201`. It would say that forcing-off tails of the β_i = 0.3 runs measure the streaming survival by age directly, and give r_dir at 64³ and 128³ with their intervals. The scorecard row would then read "at 64³ and 128³ also measured without the map". At 256³ the map is still needed, since no streaming tails were run there. Result 10 in ARGUMENT.md would need a matching amendment, which is yours to sign off.

5. **A direct test of γ(ϑ)** (`sections/07-simulations.tex:191–195` and `:201`; ARGUMENT.md result 7). The γ(ϑ) that §7.5 fits to D⊥(m)/W(m) of the β_i = 0.3, M = 64 run on each grid gives a mean streaming rate over ages 0–3 τ_A of 0.511 ± 0.018 at 64³ and 0.372 ± 0.016 at 128³ (`runs/age_fit_blocks.json`). The tails measure 0.508 ± 0.011 and 0.385 ± 0.009, with no parameter fitted to them: 0.6% and 3.5% apart, 0.1 and 0.7 standard errors. So the map from m to age, and with it the age-dependent sink, passes a direct test at both resolutions. P1 prints neither ⟨γ⟩ value at present. If you take this, the sentence in `:195` that the age dependence is "a property of the dissipation range of our 64³ runs" would gain "and the map from m to age that it rests on holds at 128³ as well, measured directly". Result 7 says the age dependence is measured at 64³ only, so this would also be an amendment.

6. **The list of causes** (`sections/07-simulations.tex:201`). P1 lists four causes of a difference that the comparison does not separate: the streaming itself, the hyperresistive breaking of frozen flux, the κ-weighting of the sink by the map from m to age, and the hypercollisions' selection of the survivors. C3 removes the third, since it uses no map. It does not separate the other three. Its estimator takes the hypercollisions' share out of the budget, but not their selection of the survivors.

7. **The power of the test** (`sections/01-intro.tex:22`, "allows a difference of up to a third"). The setup referee's rough estimate of the departure that streaming along tangled field lines gives is |r_dir − 1| ≈ O(β_i/2) ≈ 0.1–0.15, with the sign not fixed. Only C3's 64³ M = 64 bound (0.13) is firmly at that size; the M = 192 bound is 0.13 only with its two windows pooled, and about 0.24 otherwise. C2's bounds and C3's at 128³ are about twice it. If the paper takes C3, the introduction could say that one case reaches the size of the expected departure, and that the others could not have seen it. That is the honest form of "a difference of up to a third". `sections/06-twochannel.tex:13` already gives the physical reason a departure is possible (Rechester & Rosenbluth 1978), so the estimate would sit naturally there or in §7.5.

8. **Prior work** (`sections/06-twochannel.tex:13`, `sections/07-simulations.tex:201`, `sections/08-discussion.tex:12`; ARGUMENT.md "What is new"). The referee on C3 named the qualitative precedent: Schekochihin et al. (2016, JPP 82, 905820212) and Parker et al. (2016) find in drift-kinetics that the echo suppresses phase mixing and the free energy cascades to small perpendicular scales; Meyrand et al. (2019, PNAS 116, 1185) find the same in collisionless turbulence, with the compressive fluctuations cascading like a fluid passive scalar. None gives a sink rate by age or this ratio. P1 cites Meyrand et al. (2019) for the echo and the parallel cascade and Schekochihin et al. (2016) for the functional form, but not for this point. The passive-scalar passage would be stronger with them cited as the qualitative result that the s = 0 runs make quantitative. I have not opened these papers; the referee read the abstracts and knew Meyrand et al. from the literature. Corrected on 8 December, after an agent read all three in full (journal, 8 December, 14:07): only Meyrand et al. (2019), on KRMHD's compressive sector, say "passive scalar"; the 2016 pair, on electrostatic drift-kinetics, say "fluid-like", and Schekochihin et al. argue that phase mixing is negligible where the advection outpaces the streaming (their eqs. 4.19–4.20) and that each moment cascades at the fluid rate (eq. 4.22), which with their straight field lines (δB = 0, as in Parker et al.) amounts to equal rates there; Meyrand et al. add "except at the forcing scales". (Wording as the referee on C3's update of 8 December (2) corrected it, after reading the papers.) [A8] in ARGUMENT.md carries the corrected wording.

9. **The hypercollisions at β_i = 0.3.** P1 gives the hypercollisions' share of the loss only at β_i = 1, 64³, M = 32 (59%, `sections/07-simulations.tex:132`). C3 depends on it. It is 27% at 64³ with M = 64, 10% with M = 192 (11% over the run's own window, 9% over its continuation) and 38% at 128³, and at 128³ neither the sign nor the size of its effect on r_dir is bounded. If the paper takes C3, those three shares and the closure check (below) belong with it. ARGUMENT.md's "Not in this paper" already rules out reading the collisional share's fall with M as physics (line 71). The closure check is a different use: it is a sensitivity of r_dir to M.

10. **What stays out.** ARGUMENT.md "Not in this paper" (line 69): "Nor any statement that the streaming moments and a passive scalar share one sink." C3 keeps to that. It is a bound, and I would not change the line.

### The closure dependence at 64³

C3's update of 8 December adds ten forcing-off tails to the five at M = 192. They start from a 50 τ_A continuation of P1's 64³ β_i = 0.3, M = 192 run (`P1_forced-beta0p3-m192_20261110_110132`), continued from its final restart file to t = 116 with its forcing unchanged.

From 15 tails, ⟨γ⊥⟩ = 0.501 ± 0.020 at M = 192, against 0.508 ± 0.011 at M = 64. The difference is +0.007 ± 0.023, with a 95% interval of −0.045 to +0.059. Route W gives +0.017 ± 0.022.

So at 64³ no effect is resolved of a change of closure that cuts the hypercollisions' share of the loss from 27% to 10%: |Δ| ≲ 0.06 (12% of ⟨γ⊥⟩) at 95% under the tail-to-tail errors, and about 0.13 with the error scaled by the split below. r_dir at M = 192 is 0.976 ± 0.052 (0.866–1.087).

Three things limit this:
- It is a check of how sensitive ⟨γ⊥⟩ is to the closure. It does not separate the hypercollisions' selection of the survivors from the physics, since the change of M also changes the echo return and the flow.
- It says nothing about 128³, where the share is 38%.
- The two groups of M = 192 tails disagree at 2–3σ. The first five give 0.446 ± 0.032 and the ten new ones 0.542 ± 0.016. The forced run's T_st also falls 6% between its two 50 τ_A windows. The cause is not determined: the flow amplitude is the same in both groups, and one start state (t030) carries much of the split. So the pooled error may be low, and a firm statement on the closure needs about four times the tails.

For P1 this changes suggestion 9. If the paper takes C3, one sentence can give the closure check: no difference between M = 64 and M = 192 is resolved at 64³, |Δ| ≲ 0.06 in ⟨γ⊥⟩. It would sit with the hypercollisions' shares.

The update's verdicts are in `claims.md`, C3, and it is the PI's to accept.

## Numbers and checks

Every number above is from `claims.md` (C1–C3), with its second route and the critics' and referees' verdicts recorded there. If any goes into P1, it needs a row in P1's `check_numbers_rows.yaml`, with its source in this study's run outputs (`runs/stails-*/stail_sink.json`, `runs/r_vs_n/`, `runs/age_fit.json`). The streaming tails' run IDs are `05_stail-{n64,m192,n128}-tTTT_20261207_215003` (`runs.md`).
