# T(N) and m_*(N) at β_i = 0.3: the measurement

The four runs are P1's forced KRMHD runs at β_i = 0.3 and M = 64, on N³ = 64³, 96³, 128³ and 256³ grid points:
`P1_forced-beta0p3-m64_20261018_144656`, `P1_forced-beta0p3-n96_20261019_200712`,
`P1_forced-beta0p3-n128_20261018_184515` and `P1_forced-beta0p3-n256_20261031_115113`. Their time series are in
`paper/phase-velocity-slices/data/<run ID>/<run ID>.npz` (git-ignored, on the PI's laptop; the 256³ run is also on
the Modal volume `gandalf-results`, `p1-n256/beta0p3`). The units are v_A = 1 and L = 1, so k₁ = 2π and τ_A = 1.

1. **Window.** Average over the final 50 τ_A of each run: t = 16–66 at 64³ to 128³, and 10–60 at 256³. The
   averages are time-weighted over the samples in the window, because the time step varies.
2. **Free energy per moment.** W(m) is the time average of the sampled free energy of moment m, p_m⟨g_m²⟩.
3. **Perpendicular sink per moment.** D⊥(m) is the hyperresistive loss of moment m per unit time over the window.
   GANDALF damps each Fourier amplitude by exp[−η(k⊥/k_max)^{2r} dt], with k_max² = k_x² + k_y² at index
   ⌊(N − 1)/3⌋ in each direction, so the energy loss rate is D⊥(m) = 2η Σ_k (k⊥/k_max)^{2r} p_m|g_m(k)|². Here η = 300 and
   r = 2 at every N, so the dissipation scale moves out with the grid.
4. **The drain time.** 1/T is the median over 2 ≤ m ≤ 16 of D⊥(m)/W(m).
5. **The outer time.** τ_nl = 1/(k⊥,out u_out), from the window averages of the outer-scale wavenumber and velocity
   (shells k⊥/k₁ ≤ 2.5), and c_T = T/τ_nl.
6. **The break.** Fit W(m)√(2m) ∝ exp(−√(2m)/ℓ_*) over 2 ≤ m ≤ 32 and set m_* = ℓ_*²/2. In the two-channel model
   ℓ_* = sκT with s = β_i^{1/2}, so m_* = (sκT)²/2.
7. **The scaling that goes with T.** At fixed s and κ, step 6 gives m_*(N)/m_*(64) = [T(N)/T(64)]². κ₁ is
   1.10–1.14 k₁ in every run with g₀ forced (P1, section 7), so the ratio should hold to within that spread squared,
   about 7%.
8. **Fits of T(N).** Two forms, as in P1's `h1_compare_m.py`: a log form, T/τ_nl = a + b ln(N/64), and a form that
   levels off, T/τ_nl = T_∞ − B(N/64)^{−2/3}. Weighted least squares with the block errors of T/τ_nl. Each form
   predicts T/τ_nl at N = 512, and the gap between the two predictions, compared with the error a 512³ point would
   have, says whether such a point can tell them apart.

Route 1 (`t-series-check.py`) follows these steps with P1's arrays: the accumulated exact loss `acc_loss_eta` for
step 3 and P1's fit `h1lib.fit_decay` for step 6. Route 2 (`t-series-route2.py`) builds D⊥(m) and W(m) from the
sampled k⊥-shell spectra `Wmk` with the dissipation law of step 3, putting each shell at its integer k⊥, with its own
time weights and its own least-squares fit.
