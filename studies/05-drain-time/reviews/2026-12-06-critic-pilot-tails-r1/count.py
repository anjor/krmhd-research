"""Critic: tails needed for sigma_r <= 0.05 at N = 64, 128, 256, routes A and A', recomputed from my own per-tail
values (tails.py, h = 0.1) and from the student's (tail_sink.json); sigma_r at n = 5, 10; the chi^2(4) range of the
per-tail scatter and what it does to the counts; a bootstrap of the scatter over the five tails."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import chi2
ST = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time")
blk = {v["N"]: (v["mean_gamma"], v["err"]) for v in json.loads((ST / "runs/age_fit_blocks.json").read_text()).values()}
eT = 0.06 / 2.043
mine = {"A": np.array([0.1385, 0.1662, 0.3864, 0.2123, 0.4048]), "A'": np.array([0.1715, 0.2036, 0.2586, 0.2210, 0.2870])}
stud = {"A": np.array([0.14, 0.1662, 0.3862, 0.2124, 0.4127]), "A'": np.array([0.1734, 0.2037, 0.2585, 0.2211, 0.2926])}
def sig(N, x, route, n, e_T=eT):
    g, e = blk[N]; est = e / g
    eS2 = x ** 2 / n + (e_T ** 2 if route == "A'" else 0)
    return np.sqrt(eS2 / (3 * g) ** 2 + est ** 2)
def need(N, x, route, e_T=eT):
    g, e = blk[N]; est = e / g
    room = (0.05 ** 2 - est ** 2) * (3 * g) ** 2 - (e_T ** 2 if route == "A'" else 0)
    return np.inf if room <= 0 else x ** 2 / room
lo, hi = 4 / chi2.ppf(0.975, 4), 4 / chi2.ppf(0.025, 4)
print(f"chi2(4) 95% range of x^2/xhat^2: {lo:.3f} .. {hi:.2f};  of x/xhat: {np.sqrt(lo):.2f} .. {np.sqrt(hi):.2f}")
rng = np.random.default_rng(1)
for lab, v in (("mine", mine), ("student", stud)):
    x = {k: a.std(ddof=1) / a.mean() for k, a in v.items()}
    print(f"\n{lab}: x_A = {x['A']:.4f}, x_A' = {x[chr(65) + chr(39)]:.4f}, e_T = {eT:.4f}")
    for N in (64, 128, 256):
        g, e = blk[N]
        print(f" N={N}: g_st {g:.4f} e_st {e / g:.4f} S(3) {np.exp(-3 * g):.3f}")
        for r in ("A", "A'"):
            nn = need(N, x[r], r)
            rng_n = (need(N, x[r] * np.sqrt(lo), r), need(N, x[r] * np.sqrt(hi), r))
            print(f"   {r:2s}: n = {nn:7.2f} -> {np.ceil(nn):.0f};  sigma_r(5) {sig(N, x[r], r, 5):.4f}, sigma_r(10) {sig(N, x[r], r, 10):.4f}, "
                  f"sigma_r(inf) {sig(N, x[r], r, 1e12):.4f};  chi2 95% range of n: {np.ceil(rng_n[0]):.0f} .. {np.ceil(rng_n[1]):.0f}")
    # bootstrap of the scatter
    for r in ("A", "A'"):
        a = v[r]
        bs = np.array([(lambda s: s.std(ddof=1) / s.mean())(a[rng.integers(0, 5, 5)]) for _ in range(20000)])
        bs = bs[np.isfinite(bs) & (bs > 0)]
        print(f"   bootstrap x_{r}: 2.5-97.5% {np.percentile(bs, 2.5):.3f} .. {np.percentile(bs, 97.5):.3f}")
# sensitivity of route A' counts to e_T
x = stud["A'"].std(ddof=1) / stud["A'"].mean()
for e_T in (0.02, 0.0294, 0.04, 0.05):
    print(f"e_T = {e_T}: route A' n at 64/128/256 = " + ", ".join(f"{need(N, x, chr(65) + chr(39), e_T):.1f}" for N in (64, 128, 256)))
