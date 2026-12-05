"""The passive scalar's sink by age from forcing-off tails, against the streaming moments' gamma(theta).

After the scalar's forcing is switched off, the free energy W0(tau) holds the injections of every age that survive,
so (a) its loss rate is D(tau) = eps S(tau) and (b) W0(tau)/W0(0) = int_tau^inf S / int_0^inf S, with S(theta) the
survival of free energy of age theta (tau_A) and gamma = -dlnS/dtheta (1/tau_A). The test statistic is the mean sink
rate over ages 0..A, <gamma> = -ln S(A)/A, A = 3 tau_A (acceptance.yaml, age_sink_match).
  Route A: S from the exact accumulated perpendicular loss of g_0, S(tau) = D(tau)/D(0), averaged over the tails first.
  Route B: S from W0(tau): fit gamma(theta) = g0 + (g1 - g0)(1 - exp(-theta/t_c)) to the tail-averaged W0(tau)/W0(0).
The error of <gamma> is the jackknife over tails. The streaming <gamma> over 0..A comes from runs/age_fit.json.
Usage: uv run python studies/05-drain-time/code/tail_sink.py <N> <run dir> [<run dir> ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
A = 3.0
DD = 0.1          # tau_A: averaging half-width of the loss rate around tau = 0+ and tau = A


def series(run_dir: Path) -> dict:
    """tau, W0 and the loss rate of g_0 over each sample interval, from the run's npz."""
    z = np.load(run_dir / f"{run_dir.name}.npz")
    ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
    t = ts["t"] - ts["t"][0]
    D = ts["acc_loss_eta"][:, 0] / np.where(ts["acc_sum_dt"] > 0, ts["acc_sum_dt"], np.nan)
    return dict(t=t, W0=ts["pWm"][:, 0], D=D, dt=ts["acc_sum_dt"])


def s_route_a(s: dict, grid: np.ndarray) -> np.ndarray:
    """S(tau) = D(tau)/D(0+), D averaged over +-DD (interval rates sit at the interval's closing sample)."""
    t, D = s["t"][1:], s["D"][1:]
    d0 = np.nanmean(D[t <= 2 * DD])
    return np.array([np.nanmean(D[np.abs(t - g) <= DD]) for g in grid]) / d0


def gamma_of(th: np.ndarray, p) -> np.ndarray:
    return p[0] + (p[1] - p[0]) * (1 - np.exp(-th / p[2]))


def F_model(tau: np.ndarray, p) -> np.ndarray:
    th = np.linspace(0, 200, 200001)
    g = gamma_of(th, p)
    S = np.exp(-np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(th))]))
    tail = np.concatenate([np.cumsum((0.5 * (S[1:] + S[:-1]) * np.diff(th))[::-1])[::-1], [0]])
    return np.interp(tau, th, tail) / tail[0]


def mean_gamma_b(tau: np.ndarray, F: np.ndarray) -> float:
    fit = least_squares(lambda p: F_model(tau, p) - F, x0=[0.3, 0.7, 1.0], bounds=([0, 0, 0.01], [5, 5, 50]))
    th = np.linspace(0, A, 3001)
    return float(np.trapezoid(gamma_of(th, fit.x), th) / A)


def streaming(N: int) -> float:
    d = json.loads((ROOT / "studies/05-drain-time/runs/age_fit.json").read_text())
    r = next(v for v in d.values() if v["N"] == N)
    th = np.linspace(0, A, 3001)
    return float(np.trapezoid(gamma_of(th, [r["g0"], r["g1"], r["t_c"]]), th) / A)


def main() -> int:
    N = int(sys.argv[1])
    tails = [series(Path(p)) for p in sys.argv[2:]]
    grid = np.array([A])
    Sa = np.array([s_route_a(s, grid)[0] for s in tails])
    tau = np.linspace(0, min(s["t"][-1] for s in tails), 301)
    Fs = np.array([np.interp(tau, s["t"], s["W0"] / s["W0"][0]) for s in tails])
    n = len(tails)
    ga = -np.log(Sa.mean()) / A
    gb = mean_gamma_b(tau, Fs.mean(0))
    jk_a = np.array([-np.log(np.delete(Sa, i).mean()) / A for i in range(n)])
    jk_b = np.array([mean_gamma_b(tau, np.delete(Fs, i, 0).mean(0)) for i in range(n)])
    se = lambda jk: float(np.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2)))
    gs = streaming(N)
    print(f"N = {N}, {n} tails; S(3) per tail (route A): {np.round(Sa, 3).tolist()}")
    print(f"route A: <gamma_scalar> = {ga:.4f} +- {se(jk_a):.4f}")
    print(f"route B: <gamma_scalar> = {gb:.4f} +- {se(jk_b):.4f}")
    print(f"streaming <gamma> over 0-{A:g} (age_fit.json): {gs:.4f}")
    for name, g, e in (("A", ga, se(jk_a)), ("B", gb, se(jk_b))):
        r, er = g / gs, se(jk_a if name == "A" else jk_b) / gs
        verdict = ("match" if (r - 2 * er >= 0.9 and r + 2 * er <= 1.1) else
                   "differ" if (r - 2 * er > 1 or r + 2 * er < 1) else "inconclusive")
        print(f"route {name}: r = {r:.3f} +- {er:.3f}; 2-sigma {r - 2 * er:.3f}-{r + 2 * er:.3f}: {verdict}")
        print(f"  tails needed for a 2-sigma half-width of 0.10: {int(np.ceil(n * (2 * er / 0.10) ** 2))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
