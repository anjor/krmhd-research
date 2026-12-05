# How does T, the time the perpendicular cascade takes to drain the Hermite free energy, depend on the dissipation wavenumber k_d past its 256³ value, and is its growth slowing toward a limit or keeping a fixed step per doubling of k_d?

## Why it matters

P1's break in the Hermite spectrum, m_* = (c_T²/2) β_i/χ², rests on T = c_T τ_nl (`paper/phase-velocity-slices/ARGUMENT.md`). The paper's c_T = 11 to 16 is a 64³ value. In the β_i = 0.3 series T/τ_nl is 13.2 at 64³, 16.4 at 96³, 18.4 at 128³ and 24.6 at 256³. With η normalised to the grid, the dissipation wavenumber k_d moves out about 2.3 times per doubling of N, from 10 k₁ at 64³ to 55 k₁ at 256³ (`analysis/resolution_vs_n.json`), so T grows by 5 to 6 τ_nl for each such step. At β_i = 0.3, m_* is a model value, (sκT)²/2, at every resolution, so m_* moves with T². If T's growth is slowing, P1 can state c_T and m_* as properties of the turbulence, with a limit still to be reached. If T keeps a fixed step per doubling of k_d, as a passive scalar does in a smooth flow, the break is set by the dissipation range of the runs, and P1 has to say so. The answer also decides how P1 compares with Meyrand et al. (2019).

## What would change our mind

P1 treats T as a time that the Alfvénic turbulence sets, T = c_T τ_nl with c_T a constant of order ten. The next point past 256³ is judged against the two forms fitted to the 64³–256³ series with its four-block errors. The first, a + b ln(N/64), keeps a fixed step per doubling and predicts T/τ_nl = 30.1 ± 0.9 at 512³. The second, T_∞ − B(N/64)^(−2/3), slows toward a limit and predicts 26.3 ± 1.2. A point near 30 keeps the fixed step; a point near 26 or below shows the growth slowing. One point cannot show that T has stopped. The passive-scalar control (s ≈ 0) measures the residence time of a scalar in the same turbulence. If it tracks T at 128³ and 256³, its value past 256³ stands in for T's.

## What the study produces

A number and a verdict for P1's revision: T/τ_nl at the next k_d past 256³, or its passive-scalar stand-in, with its error; which of the two forms it favours and by how many standard errors; and with it the model m_* = (sκT)²/2. The runs and their analysis become part of P1's evidence.
