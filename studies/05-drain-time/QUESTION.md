# Does T, the time the perpendicular cascade takes to drain the Hermite free energy, stop depending on the dissipation once the resolution goes past 256³, or does it keep growing with each doubling?

## Why it matters

P1's break in the Hermite spectrum, m_* = (c_T²/2) β_i/χ², rests on T = c_T τ_nl (`paper/phase-velocity-slices/ARGUMENT.md`). The paper's c_T = 11 to 16 is a 64³ value. In the β_i = 0.3 series T/τ_nl is 13.2 at 64³, 16.4 at 96³, 18.4 at 128³ and 24.6 at 256³ (`paper/phase-velocity-slices/.loop/results/numbers-20261126.md`, section 2). That is a rise of 5 to 6 τ_nl per doubling, and between 64³ and 256³ it moves m_* by a factor of 3.3. If T converges, P1 can state c_T and m_* as properties of the turbulence. If T keeps growing, the break is set by the dissipation range of the runs, and P1 has to say so. The answer also decides how P1 compares with Meyrand et al. (2019), since the resolution trend so far moves away from their result.

## What would change our mind

P1 treats T as a time that the Alfvénic turbulence sets, T = c_T τ_nl with c_T a constant of order ten. The paper does not yet claim that T is independent of the dissipation. A 512³ run at β_i = 0.3 whose T/τ_nl rises again by about the 128³-to-256³ step, to about 30, would show that T is still set by the dissipation. A rise from 256³ to 512³ that is consistent with zero within the block errors, about 0.6 τ_nl at 256³, would show T converging.

## What the study produces

A number and a verdict for P1's revision: T/τ_nl at β_i = 0.3 beyond 256³ with its error, and whether the T(N) series has converged. If it has converged, the study gives the converged c_T and m_* for the paper. If it has not, it gives how T scales with the resolution and the dissipation, so that the paper can state m_* as a property of the dissipation range. The runs and their analysis become part of P1's evidence.
