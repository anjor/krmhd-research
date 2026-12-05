#!/usr/bin/env python
"""Figure for the 05-drain-time report: T/tau_nl against N with the two fits carried to 512^3, and where the
dissipation sits relative to the grid.

(a) c_T = T/tau_nl at beta_i = 0.3, M = 64, for N = 64, 96, 128, 256, with P1's four-block standard errors
    (h1_resolution_n.json), the weighted fits a + b ln(N/64) and T_inf - B (N/64)^(-2/3) (derivations/t-series.md,
    step 8, values from t-series-check.py) and their 512^3 predictions with 1-sigma bands (the levelling form's
    error scaled by sqrt(chi^2/dof), as the critic did).
(b) Compensated Alfvenic spectrum k_perp^(5/3) E_A(k_perp), normalised to its mean over 3-8 k_1, against
    k_perp/k_edge, k_edge = (N - 1)//3 k_1 (analysis/resolution_vs_n.py's inputs).
Writes analysis/figures/t_series.pdf and .png. Usage, from the repository root:
    uv run python studies/05-drain-time/analysis/fig_t_series.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "paper" / "phase-velocity-slices" / "data"
RUNS = {64: "P1_forced-beta0p3-m64_20261018_144656", 96: "P1_forced-beta0p3-n96_20261019_200712",
        128: "P1_forced-beta0p3-n128_20261018_184515", 256: "P1_forced-beta0p3-n256_20261031_115113"}
plt.rcParams.update({"text.usetex": True, "font.size": 10, "font.family": "serif"})


def fits(N: np.ndarray, y: np.ndarray, sig: np.ndarray, Nx: np.ndarray) -> dict:
    out = {}
    for name, f in (("log", lambda n: np.log(n / 64.0)), ("level", lambda n: -(n / 64.0) ** (-2.0 / 3.0))):
        A = np.stack([np.ones_like(N), f(N)], 1)
        Aw = A / sig[:, None]
        coef, *_ = np.linalg.lstsq(Aw, y / sig, rcond=None)
        cov = np.linalg.inv(Aw.T @ Aw)
        chi2 = float(np.sum(((A @ coef - y) / sig) ** 2))
        X = np.stack([np.ones_like(Nx), f(Nx)], 1)
        scale = max(1.0, np.sqrt(chi2 / 2.0))
        out[name] = (X @ coef, scale * np.sqrt(np.einsum("ij,jk,ik->i", X, cov, X)), coef, chi2)
    return out


def main() -> None:
    d = json.load(open(DATA / "h1_resolution_n.json"))["0.3"]["T_of_N"]
    N = np.array(d["N"])
    y = np.array(d["T_over_tau_nl"])
    sig = np.array(d["sigma"])
    Nx = np.geomspace(64, 512, 100)
    f = fits(N, y, sig, Nx)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    cols = plt.get_cmap("tab10").colors
    for (name, lab), c in zip((("log", r"$a + b\ln(N/64)$"), ("level", r"$T_\infty - B(N/64)^{-2/3}$")), cols[:2]):
        m, s, coef, chi2 = f[name]
        a.plot(Nx, m, color=c, lw=1.2, label=lab + rf" ($\chi^2 = {chi2:.1f}$)")
        a.fill_between(Nx[Nx >= 256], (m - s)[Nx >= 256], (m + s)[Nx >= 256], color=c, alpha=0.2, lw=0)
    a.errorbar(N, y, yerr=sig, fmt="o", color="k", ms=4, capsize=2, label=r"$\beta_i = 0.3$, $M = 64$")
    a.set_xscale("log")
    a.set_xticks([64, 128, 256, 512])
    a.set_xticklabels(["64", "128", "256", "512"])
    a.minorticks_off()
    a.set_xlabel(r"$N$")
    a.set_ylabel(r"$T/\tau_{\rm nl}$")
    a.legend(fontsize=7, frameon=False, loc="upper left")
    a.text(0.97, 0.05, "(a)", transform=a.transAxes, ha="right")

    for (n, run), c in zip(RUNS.items(), plt.get_cmap("viridis")(np.linspace(0, 0.85, 4))):
        with np.load(DATA / run / f"{run}.npz") as z:
            t = z["ts__t"]
            keep = t >= t[-1] - 50.0
            E = z["ts__EAk"][keep].mean(0)
        k = np.arange(len(E), dtype=float)
        comp = k ** (5 / 3) * E
        comp /= comp[(k >= 3) & (k <= 8)].mean()
        edge = (n - 1) // 3
        sel = (k >= 1) & (k <= edge * np.sqrt(2))
        b.plot(k[sel] / edge, comp[sel], color=c, lw=1.2, label=rf"${n}^3$")
    b.axvline(1.0, color="0.6", lw=0.6, ls="--")
    b.set_yscale("log")
    b.set_ylim(1e-3, 3)
    b.set_xlabel(r"$k_\perp/k_{\rm edge}$")
    b.set_ylabel(r"$k_\perp^{5/3}E_A(k_\perp)$, normalised")
    b.legend(fontsize=7, frameon=False, loc="lower left")
    b.text(0.97, 0.9, "(b)", transform=b.transAxes, ha="right")
    fig.tight_layout()
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"t_series.{ext}", dpi=200)


if __name__ == "__main__":
    main()
