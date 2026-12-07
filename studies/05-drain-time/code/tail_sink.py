"""The passive scalar's sink by age from forcing-off tails, against the streaming moments' gamma(theta).

After the scalar's forcing is switched off, the free energy W0(tau) holds the injections of every age that survive.
In the ensemble over start states drawn from the forced steady state, (a) the loss rate of g_0 is <D(tau)> = eps S(tau)
and (b) <W0(0)> = eps T_ps, with S(theta) the survival of free energy of age theta (tau_A), gamma = -dlnS/dtheta
(1/tau_A) and T_ps = int S the scalar's residence time. The test statistic is the mean sink rate over ages 0..A,
<gamma> = -ln S(A)/A, A = 3 tau_A (acceptance.yaml, age_sink_match). The ratio r = <gamma_scalar>/<gamma_streaming>
is reported with its 95% interval, t quantile with (blocks - 1) degrees of freedom: "differ" when the interval
excludes 1, otherwise the bound it sets on |r - 1| (pass rule of the check-in of 6 December, decision 1(a)).
  Route A:  S(A) = <D(A)>/eps, the tail mean of the loss rate over the injection rate of the forced run
            (referee, reviews/2026-12-05-referee-age-test-r1.md).
  Route A': S(A) = T_ps sum_i D_i(A) / sum_i W0_i(0), the ratio of the tail means, with T_ps measured on the forced
            run. It uses each tail's own content at the switch-off as a control variate.
  Route B:  gamma(theta) = g0 + (g1 - g0)(1 - exp(-theta/t_c)) fitted, on a log scale, to the ratio of sums
            sum_i W0_i(tau) / sum_i W0_i(0) = int_tau S / int S over tau with that ratio above 1e-3 (critic,
            reviews/2026-12-06-critic-pilot20-r1.md: the mean of per-tail ratios weights low-content tails up).
            It also reports the T_ps = int S the fit implies, against the measured one.
Errors are jackknife over blocks of --block adjacent tails, ordered by start time (default 1; the start states share
a slow variation of the scalar's content, so use blocks spanning >= 20 tau_A when they lie 5 tau_A apart); route A'
adds the T_ps error in quadrature. The streaming <gamma> over 0..A and its
block error come from runs/age_fit.json and runs/age_fit_blocks.json.
Usage: uv run python studies/05-drain-time/code/tail_sink.py N eps T_ps T_ps_err out_dir [--block K] run_dir [run_dir ...]
Writes <out_dir>/tail_sink.json and <out_dir>/tail_sink.{pdf,png}.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "studies/05-drain-time"
A = 3.0
DD = 0.1          # tau_A: averaging half-width of the loss rate about an age


def series(run_dir: Path) -> dict:
    """Age tau (tau_A), W0 and the exact loss rate of g_0 over each sample interval, from the run's npz."""
    z = np.load(run_dir / f"{run_dir.name}.npz")
    ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
    t = ts["t"] - ts["t"][0]
    D = ts["acc_loss_eta"][:, 0] / np.where(ts["acc_sum_dt"] > 0, ts["acc_sum_dt"], np.nan)
    return dict(name=run_dir.name, t=t, W0=ts["pWm"][:, 0], D=D)


def d_at(s: dict, age: float) -> float:
    """Loss rate of g_0 averaged over +-DD about an age (interval rates sit at the interval's closing sample)."""
    t, D = s["t"][1:], s["D"][1:]
    return float(np.nanmean(D[np.abs(t - age) <= DD]))


def gamma_of(th: np.ndarray, p) -> np.ndarray:
    return p[0] + (p[1] - p[0]) * (1 - np.exp(-th / p[2]))


def s_of(th: np.ndarray, p) -> np.ndarray:
    g = gamma_of(th, p)
    return np.exp(-np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(th))]))


def F_model(tau: np.ndarray, p) -> np.ndarray:
    th = np.linspace(0, 200, 200001)
    S = s_of(th, p)
    tail = np.concatenate([np.cumsum((0.5 * (S[1:] + S[:-1]) * np.diff(th))[::-1])[::-1], [0]])
    return np.interp(tau, th, tail) / tail[0]


def fit_b(tau: np.ndarray, F: np.ndarray) -> tuple[float, float]:
    """<gamma> over 0..A and the implied T_ps = int S from the model fitted to log F where F > 1e-3."""
    k = F > 1e-3
    fit = least_squares(lambda p: np.log(F_model(tau[k], p)) - np.log(F[k]), x0=[0.3, 0.7, 1.0],
                        bounds=([0, 0, 0.01], [5, 5, 50]))
    th = np.linspace(0, A, 3001)
    big = np.linspace(0, 200, 200001)
    return float(np.trapezoid(gamma_of(th, fit.x), th) / A), float(np.trapezoid(s_of(big, fit.x), big))


def streaming(N: int) -> tuple[float, float, list[float]]:
    """Streaming <gamma> over 0..A, its block error, and the fitted (g0, g1, t_c), at N."""
    fit = next(v for v in json.loads((STUDY / "runs/age_fit.json").read_text()).values() if v["N"] == N)
    blk = next(v for v in json.loads((STUDY / "runs/age_fit_blocks.json").read_text()).values() if v["N"] == N)
    return blk["mean_gamma"], blk["err"], [fit["g0"], fit["g1"], fit["t_c"]]


def jk_se(jk: np.ndarray) -> float:
    n = len(jk)
    return float(np.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2)))


def verdict(r: float, er: float, dof: int) -> dict:
    """The 95% interval of r (t quantile, dof degrees of freedom) and its reading under age_sink_match."""
    q = float(student_t.ppf(0.975, dof))
    lo, hi = r - q * er, r + q * er
    differ = lo > 1 or hi < 1
    return dict(t=q, dof=dof, interval=[lo, hi], outcome="differ" if differ else "bound",
                bound=None if differ else max(1 - lo, hi - 1))


def main() -> int:
    args = sys.argv[1:]
    block = 1
    if "--block" in args:
        i = args.index("--block"); block = int(args[i + 1]); del args[i:i + 2]
    N, eps, Tps, Tps_err = int(args[0]), float(args[1]), float(args[2]), float(args[3])
    out = Path(args[4])
    dirs = sorted((Path(p.rstrip("/")) for p in args[5:]), key=lambda d: int(re.search(r"-t(\d{3})_", d.name).group(1)))
    tails = [series(d) for d in dirs]
    n = len(tails)
    blocks = [list(range(i, min(i + block, n))) for i in range(0, n, block)]
    D0 = np.array([d_at(s, DD) for s in tails])
    DA = np.array([d_at(s, A) for s in tails])
    W00 = np.array([s["W0"][0] for s in tails])
    tau = np.linspace(0, min(s["t"][-1] for s in tails), 301)
    Fs = np.array([np.interp(tau, s["t"], s["W0"] / s["W0"][0]) for s in tails])
    Ws = np.array([np.interp(tau, s["t"], s["W0"]) for s in tails])          # W0_i(tau), for the ratio of sums
    keep = lambda b: np.setdiff1d(np.arange(n), b)
    fsum = lambda idx: Ws[idx].sum(0) / Ws[idx, 0].sum()

    g_a = lambda d: -np.log(d.mean() / eps) / A
    g_r = lambda d, w: -np.log(Tps * d.sum() / w.sum()) / A
    est = {
        "A": (g_a(DA), jk_se(np.array([g_a(DA[keep(b)]) for b in blocks]))),
        "A'": (g_r(DA, W00), float(np.hypot(jk_se(np.array([g_r(DA[keep(b)], W00[keep(b)]) for b in blocks])),
                                           Tps_err / Tps / A))),
        "B": (fit_b(tau, fsum(np.arange(n)))[0], jk_se(np.array([fit_b(tau, fsum(keep(b)))[0] for b in blocks]))),
    }
    Tps_b = fit_b(tau, fsum(np.arange(n)))[1]
    gs, gs_err, p_st = streaming(N)
    per_tail = {"D(0+)/eps": D0 / eps, "S(3) = D(3)/eps": DA / eps, "D(3)/D(0+)": DA / D0,
                "T_ps D(3)/W0(0)": Tps * DA / W00, "W0(3)/W0(0)": np.array([np.interp(A, s["t"], s["W0"] / s["W0"][0]) for s in tails]),
                "W0(0)/(eps T_ps)": W00 / (eps * Tps)}
    res = dict(N=N, eps=eps, T_ps=Tps, T_ps_err=Tps_err, ages=[0.0, A], block=block, route_B_implied_T_ps=Tps_b,
               tails=[s["name"] for s in tails],
               per_tail={k: dict(values=np.round(v, 4).tolist(), mean=float(v.mean()), rel_scatter=float(v.std(ddof=1) / v.mean()))
                         for k, v in per_tail.items()},
               streaming=dict(mean_gamma=gs, err=gs_err, fit=p_st), routes={})
    print(f"N = {N}, {n} tails, jackknife over {len(blocks)} blocks of {block}; route B's fit implies T_ps = {Tps_b:.3f} "
          f"(measured {Tps})")
    for k, v in res["per_tail"].items():
        print(f"  {k:18s} {v['values']}  mean {v['mean']:.3f}, rel. scatter {v['rel_scatter']:.3f}")
    print(f"streaming <gamma> over 0-{A:g}: {gs:.4f} +- {gs_err:.4f}")
    for name, (g, e) in est.items():
        r = g / gs
        er = r * np.hypot(e / g, gs_err / gs)
        v = verdict(r, er, len(blocks) - 1)
        res["routes"][name] = dict(mean_gamma=g, err=e, r=r, r_err=er, verdict=v)
        reading = "differ" if v["outcome"] == "differ" else f"|r - 1| <= {v['bound']:.3f}"
        print(f"route {name:2s}: <gamma_scalar> = {g:.4f} +- {e:.4f};  r = {r:.3f} +- {er:.3f} "
              f"(95%, t = {v['t']:.2f}: {v['interval'][0]:.3f}-{v['interval'][1]:.3f}): {reading}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "tail_sink.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"text.usetex": True, "font.size": 10, "font.family": "serif"})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
    th = np.linspace(0, tau[-1], 1501)
    cols = plt.get_cmap("tab10").colors if n <= 10 else [plt.get_cmap("viridis")(i / (n - 1)) for i in range(n)]
    for i, s in enumerate(tails):
        t = s["t"][1:]
        ax[0].plot(t, s["D"][1:] / eps, color=cols[i], lw=0.6, alpha=0.7)
        ax[1].plot(s["t"], s["W0"] / s["W0"][0], color=cols[i], lw=0.6, alpha=0.7)
    ax[0].plot(th, s_of(th, p_st), "k--", lw=1.2, label=r"streaming $\gamma(\vartheta)$, $\beta_i=0.3$")
    ax[1].plot(tau, fsum(np.arange(n)), "k", lw=1.2, label=r"$\sum_i W_{0,i}(\tau)/\sum_i W_{0,i}(0)$")
    ax[1].plot(th, F_model(th, p_st), "k--", lw=1.2, label=r"streaming $\gamma(\vartheta)$")
    for a in ax:
        a.axvline(A, color="0.6", lw=0.6)
        a.set_yscale("log")
        a.set_xlabel(r"$\tau/\tau_A$ since the switch-off")
        a.set_xlim(0, tau[-1])
    ax[0].set_ylim(5e-3, 3)
    ax[1].set_ylim(1e-3, 1.2)
    ax[0].set_ylabel(r"$D_{\perp,0}(\tau)/\varepsilon$")
    ax[1].set_ylabel(r"$W_0(\tau)/W_0(0)$")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].legend(frameon=False, fontsize=8)
    fig.savefig(out / "tail_sink.pdf")
    fig.savefig(out / "tail_sink.png", dpi=200)
    return 0


if __name__ == "__main__":
    sys.exit(main())
