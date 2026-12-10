#!/usr/bin/env python
"""The age-dependent sink at each resolution, and the survival by age measured from forcing-off tails (section 5.6).

(a) The age-dependent sink gamma(theta) = g0 + (g1 - g0)(1 - exp(-theta/t_c)) (1/tau_A; theta the age of the free
    energy in tau_A), fitted through P1's age model to D_perp(m)/W(m), 1 <= m <= M/2, of the streaming runs at
    beta_i = 0.3 and M = 64 on 64^3, 96^3, 128^3 and 256^3 grid points (studies/05-drain-time/runs/age_fit.json,
    written by studies/05-drain-time/code/age_fit.py; the fit errors there are from the Jacobian, scaled by the
    residual), with the gamma(theta) fitted at beta_i = 0.1, M = 64 and 64^3 (data/h1_age_model.json, written by
    analysis/h1_age_model.py) as a reference.
(b) The survival S(theta) = exp(-int_0^theta gamma) of those fits, against the survival measured directly from
    forcing-off tails, with no map from m to age:
      - the passive scalar (s = 0), route A' of studies/05-drain-time/code/tail_sink.py:
        S_sc(theta) = T_ps sum_i D_i(theta) / sum_i W0_i(0), with D_i the loss rate of g_0 averaged over +-0.1 tau_A
        about theta and T_ps the scalar's residence time in its forced run; 20 tails at 64^3, 10 at 128^3 and 256^3
        (runs/pilot-tails-n64-20/, runs/tails-n128-b2/, runs/tails-n256-b2/);
      - the beta_i = 0.3, M = 64 streaming runs, route A' of studies/05-drain-time/code/stail_sink.py: the
        perpendicular survival S_perp(theta), steps 6 and 9 of derivations/streaming-tails.md, normalised by
        eps_eff = sum_i W_i(0) / (n T_st); 20 tails at 64^3 and 5 at 128^3 (runs/stails-n64-20/, the 20-tail case of
        claim C3, and runs/stails-n128-b2/).
    The estimators are the study's own functions, imported from those two scripts. The error of ln S at each age is
    the jackknife over the same groups of neighbouring tails as the quoted rates (from the block size each tail_sink.json
    and stail_sink.json records), with the error of T_ps or T_st added in quadrature; at theta = 3 tau_A it reproduces
    the quoted error of the mean rate <gamma> = -ln S(3)/3, which the script checks against the saved JSON.

Reads saved outputs only: the JSON summaries above and the tails' .npz under studies/05-drain-time/data/ (and
data/h1_age_model.json). Writes figures/h1_age_tails.{pdf,png} and data/h1_age_tails.json.

Usage (from the repository root):
    uv run python paper/phase-velocity-slices/analysis/h1_age_tails.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as FS  # noqa: E402

REPO = FS.REPO
STUDY = REPO / "studies/05-drain-time"
A = 3.0                                              # tau_A: the ages compared (acceptance.yaml, age_sink_match)
MARK_AGES = np.round(np.arange(0.0, A + 1e-9, 0.5), 10)   # tau_A: ages at which the measured survival is plotted
REF_JSON = FS.DATA / "h1_age_model.json"             # gamma(theta) fitted at beta_i = 0.1, M = 64, 64^3
FIT_JSON = STUDY / "runs/age_fit.json"
FIT_BLOCKS_JSON = STUDY / "runs/age_fit_blocks.json"
SCALAR = {64: STUDY / "runs/pilot-tails-n64-20/tail_sink.json",
          128: STUDY / "runs/tails-n128-b2/tail_sink.json",
          256: STUDY / "runs/tails-n256-b2/tail_sink.json"}
STREAMING = {64: STUDY / "runs/stails-n64-20/stail_sink.json",
             128: STUDY / "runs/stails-n128-b2/stail_sink.json"}
LINESTYLE = {64: "--", 96: ":", 128: "-.", 256: "-"}  # as in fig:resolution-n
MARKER = {64: "o", 128: "s", 256: "^"}
OFFSET = {("sc", 64): -0.06, ("st", 64): -0.03, ("sc", 128): 0.0, ("st", 128): 0.03, ("sc", 256): 0.06}


def rel(p: Path) -> str:
    """Path relative to the repository root, for the JSON."""
    return str(p.resolve().relative_to(REPO))


def load_module(name: str) -> ModuleType:
    """Import one of the study's analysis scripts by path (it is not a package)."""
    spec = importlib.util.spec_from_file_location(name, STUDY / "code" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gamma_of(th: np.ndarray, g0: float, g1: float, tc: float) -> np.ndarray:
    """gamma(theta) = g0 + (g1 - g0)(1 - exp(-theta/t_c)), 1/tau_A."""
    return g0 + (g1 - g0) * (1.0 - np.exp(-th / tc))


def int_gamma(th: np.ndarray, g0: float, g1: float, tc: float) -> np.ndarray:
    """int_0^theta gamma = g1 theta - (g1 - g0) t_c (1 - exp(-theta/t_c)), so S = exp(-int_0^theta gamma)."""
    return g1 * th - (g1 - g0) * tc * (1.0 - np.exp(-th / tc))


def residence(g0: float, g1: float, tc: float) -> float:
    """int_0^inf S dtheta (tau_A), on a fine grid to 200 tau_A."""
    th = np.linspace(0.0, 200.0, 400001)
    return float(np.trapezoid(np.exp(-int_gamma(th, g0, g1, tc)), th))


def fit_entry(rid: str, v: dict, blocks: dict | None, src: list[Path]) -> dict:
    """Parameters of one gamma(theta) fit and the numbers derived from them."""
    g0, g1, tc = v["g0"], v["g1"], v["t_c"]
    mean = float(int_gamma(np.array(A), g0, g1, tc) / A)
    out = dict(run=rid, N=v.get("N"), g0=g0, g1=g1, t_c=float(tc), sig_g0_g1_t_c=v.get("sig"),
               fit_at_bound=v.get("any_bound"), rms_ln_residual=v.get("rms_ln"),
               slope_at_0=(g1 - g0) / tc, gamma_0=float(gamma_of(np.array(0.0), g0, g1, tc)),
               gamma_3=float(gamma_of(np.array(A), g0, g1, tc)), S_3=float(np.exp(-A * mean)),
               mean_gamma_0_3=mean, T_ps_implied=residence(g0, g1, tc), age90_top=v.get("age90_top"),
               sources=[rel(p) for p in src])
    if blocks is not None:
        out.update(mean_gamma_0_3_saved=blocks["mean_gamma"], mean_gamma_0_3_err=blocks["err"])
    return out


def jk(vals: np.ndarray) -> np.ndarray:
    """Jackknife standard error over the first axis (the leave-one-group-out estimates)."""
    n = len(vals)
    return np.sqrt((n - 1) / n * np.sum((vals - vals.mean(0)) ** 2, axis=0))


def groups(n: int, block: int) -> list[list[int]]:
    """Groups of `block` neighbouring tails, in the order of their start times."""
    return [list(range(i, min(i + block, n))) for i in range(0, n, block)]


def find_runs(names: list[str]) -> list[Path]:
    """The tails' run folders under studies/05-drain-time/data/, by name."""
    found = {p.name: p for p in (STUDY / "data").rglob("P1_*") if p.is_dir()}
    missing = [n for n in names if n not in found]
    if missing:
        raise SystemExit(f"tail folders not found under {STUDY / 'data'}: {missing}")
    return [found[n] for n in names]


def scalar_survival(TS: ModuleType, js: Path, ages: np.ndarray) -> dict:
    """Route A' of tail_sink.py at each age: S_sc(theta) = T_ps sum_i D_i(theta) / sum_i W0_i(0)."""
    saved = json.loads(js.read_text())
    tails = [TS.series(d) for d in find_runs(saved["tails"])]
    Tps, Tps_err, block = float(saved["T_ps"]), float(saved["T_ps_err"]), int(saved["block"])
    D = np.array([[TS.d_at(s, a) for a in ages] for s in tails])          # tails x ages
    W00 = np.array([s["W0"][0] for s in tails])

    def lnS(idx: np.ndarray) -> np.ndarray:
        return np.log(Tps * D[idx].sum(0) / W00[idx].sum())

    n = len(tails)
    gr = groups(n, block)
    ln = lnS(np.arange(n))
    err = np.hypot(jk(np.array([lnS(np.setdiff1d(np.arange(n), g)) for g in gr])), Tps_err / Tps)
    return dict(ln=ln, err=err, n=n, block=block, groups=len(gr), T_ps=Tps, T_ps_err=Tps_err, saved=saved,
                folder=rel(STUDY / "data"))


def streaming_survival(SS: ModuleType, js: Path) -> dict:
    """Route A' of stail_sink.py: S_perp(theta) on its grid of ages, eps_eff = sum_i W_i(0)/(n T_st)."""
    saved = json.loads(js.read_text())
    tails = [SS.tail(d) for d in find_runs(saved["tails"])]
    T_st, T_st_err, block = saved["parent_rates"]["T_st"], saved["parent_rates"]["T_st_err"], int(saved["block"])

    def est(ts: list[dict]) -> dict:
        return SS.estimate(ts, sum(float(s["W"][0]) for s in ts) / (len(ts) * T_st))

    n = len(tails)
    gr = groups(n, block)
    full = est(tails)
    ln = np.log(full["S_perp"])
    loo = np.array([np.log(est([tails[i] for i in range(n) if i not in g])["S_perp"]) for g in gr])
    err = np.hypot(jk(loo), T_st_err / T_st)
    return dict(ages=full["ages"], ln=ln, err=err, n=n, block=block, groups=len(gr), T_st=T_st, T_st_err=T_st_err,
                gamma_perp=full["gamma_perp"], saved=saved)


def at_ages(ages: np.ndarray, grid: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Values of y on its grid at the given ages (which lie on the grid)."""
    idx = [int(np.argmin(np.abs(grid - a))) for a in ages]
    assert np.allclose(grid[idx], ages), "marker ages must lie on the estimator's grid"
    return y[idx]


def check(name: str, ok: bool, detail: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} :: {detail}")
    if not ok:
        raise SystemExit(f"check failed: {name}")


def main() -> int:
    TS, SS = load_module("tail_sink"), load_module("stail_sink")
    fits_saved = json.loads(FIT_JSON.read_text())
    blocks_saved = json.loads(FIT_BLOCKS_JSON.read_text())
    ref_saved = json.loads(REF_JSON.read_text())

    # ---- the gamma(theta) fits -----------------------------------------------------------------------------------
    fits: dict[int, dict] = {}
    for rid, v in fits_saved.items():
        f = fit_entry(rid, v, blocks_saved.get(rid), [FIT_JSON, FIT_BLOCKS_JSON])
        check(f"<gamma>_0-3 of the {v['N']}^3 fit", abs(f["mean_gamma_0_3"] - f["mean_gamma_0_3_saved"]) < 1e-3,
              f"{f['mean_gamma_0_3']:.4f} from the parameters, {f['mean_gamma_0_3_saved']:.4f} saved")
        check(f"T_ps implied by the {v['N']}^3 fit", abs(f["T_ps_implied"] - v["T_ps_pred"]) < 0.01,
              f"{f['T_ps_implied']:.3f} against {v['T_ps_pred']:.3f} saved")
        fits[int(v["N"])] = f
    rp = ref_saved["gamma_params"]
    ref = fit_entry(ref_saved["fit"], dict(g0=rp["g0"], g1=rp["g1"], t_c=rp["t_c"], N=64), None, [REF_JSON])
    ref["beta_i"] = 0.1
    ref["note"] = "no fit errors are saved for this fit"
    check("T_ps implied by the beta_i = 0.1 fit", abs(ref["T_ps_implied"] - 2.09) < 0.005,
          f"{ref['T_ps_implied']:.3f} against 2.09 in section 5.6")

    # ---- the measured survival -------------------------------------------------------------------------------------
    scal: dict[int, dict] = {}
    for N, js in SCALAR.items():
        r = scalar_survival(TS, js, np.round(np.arange(0.0, A + 1e-9, 0.1), 10))
        r["ages"] = np.round(np.arange(0.0, A + 1e-9, 0.1), 10)
        g, e = -r["ln"][-1] / A, r["err"][-1] / A
        sv = r["saved"]["routes"]["A'"]
        check(f"scalar <gamma> at {N}^3", abs(g - sv["mean_gamma"]) < 1e-6 and abs(e - sv["err"]) < 1e-6,
              f"{g:.4f} +- {e:.4f} against {sv['mean_gamma']:.4f} +- {sv['err']:.4f} saved")
        scal[N] = r
    strm: dict[int, dict] = {}
    for N, js in STREAMING.items():
        r = streaming_survival(SS, js)
        g, e = -r["ln"][-1] / A, r["err"][-1] / A
        sv = r["saved"]["routes"]["A'"]
        check(f"streaming <gamma_perp> at {N}^3", abs(g - sv["gamma_perp"]) < 1e-6 and abs(e - sv["err"]) < 1e-6,
              f"{g:.4f} +- {e:.4f} against {sv['gamma_perp']:.4f} +- {sv['err']:.4f} saved")
        strm[N] = r

    # ---- JSON ------------------------------------------------------------------------------------------------------
    def meas_entry(r: dict, kind: str, js: Path) -> dict:
        ln_m, er_m = at_ages(MARK_AGES, r["ages"], r["ln"]), at_ages(MARK_AGES, r["ages"], r["err"])
        e = dict(tails=r["n"], tails_per_group=r["block"], jackknife_groups=r["groups"],
                 mean_gamma_0_3=float(-r["ln"][-1] / A), mean_gamma_0_3_err=float(r["err"][-1] / A),
                 S_3=float(np.exp(r["ln"][-1])), S_0=float(np.exp(r["ln"][0])),
                 S_at_ages={f"{a:g}": float(np.exp(x)) for a, x in zip(MARK_AGES, ln_m)},
                 ln_S_err_at_ages={f"{a:g}": float(x) for a, x in zip(MARK_AGES, er_m)},
                 source=rel(js), tail_folders=sorted({rel(p.parent) for p in find_runs(r["saved"]["tails"])}))
        if kind == "scalar":
            sv = r["saved"]["routes"]["A'"]
            e.update(T_ps=r["T_ps"], T_ps_err=r["T_ps_err"], route="A' (tail_sink.py)",
                     ratio_to_streaming_fit=sv["r"], ratio_to_streaming_fit_err=sv["r_err"],
                     ratio_to_streaming_fit_95=sv["verdict"]["interval"])
        else:
            sv = r["saved"]["routes"]["A'"]
            e.update(T_st=r["T_st"], T_st_err=r["T_st_err"], route="A' (stail_sink.py), perpendicular survival",
                     hypercollision_share_of_loss=r["saved"]["parent_rates"]["nu_share"],
                     r_dir=sv["r_dir"], r_dir_err=sv["r_err"], r_dir_95=sv["verdict"]["interval"],
                     r_dir_scalar_source=r["saved"]["scalar_json"])
        return e

    out = dict(
        description="Numbers behind figures/h1_age_tails: gamma(theta) fits (1/tau_A, t_c in tau_A) and the survival "
                    "S(theta) measured from forcing-off tails; mean rates <gamma> = -ln S(3 tau_A)/(3 tau_A) = "
                    "(1/3) int_0^3 gamma; errors of the fitted parameters from the Jacobian (age_fit.py), of the "
                    "fits' <gamma> from blocks of the forced window (age_fit_blocks.py), of the tails' from a "
                    "jackknife over groups of neighbouring tails with the T_ps or T_st error in quadrature.",
        script=rel(Path(__file__)), ages_compared=[0.0, A],
        fits_beta0p3_M64={str(N): fits[N] for N in sorted(fits)}, fit_beta0p1_M64_n64=ref,
        scalar_tails={str(N): meas_entry(scal[N], "scalar", SCALAR[N]) for N in sorted(scal)},
        streaming_tails_beta0p3_M64={str(N): meas_entry(strm[N], "streaming", STREAMING[N]) for N in sorted(strm)})
    (FS.DATA / "h1_age_tails.json").write_text(json.dumps(out, indent=1) + "\n")

    # ---- figure ----------------------------------------------------------------------------------------------------
    fcfg = FS.style_config()
    pal = fcfg["palette"]
    c_st, c_sc, c_ref = pal[1], pal[2], "0.55"       # beta_i = 0.3 orange as in fig:resolution-n; scalar green

    def draw(plt) -> object:
        fig, ax = plt.subplots(1, 2, figsize=(fcfg["double_width_in"], 2.6))
        th = np.linspace(0.0, A, 601)
        for N in sorted(fits):
            f = fits[N]
            ax[0].plot(th, gamma_of(th, f["g0"], f["g1"], f["t_c"]), LINESTYLE[N], color=c_st, lw=1.1,
                       label=rf"$\beta_i=0.3$, ${N}^3$")
        ax[0].plot(th, gamma_of(th, ref["g0"], ref["g1"], ref["t_c"]), "-", color=c_ref, lw=0.7,
                   label=r"$\beta_i=0.1$, $64^3$")
        for N in (64, 128, 256):
            f = fits[N]
            ax[1].plot(th, np.exp(-int_gamma(th, f["g0"], f["g1"], f["t_c"])), LINESTYLE[N], color=c_st, lw=1.1)
        ax[1].plot(th, np.exp(-int_gamma(th, ref["g0"], ref["g1"], ref["t_c"])), "-", color=c_ref, lw=0.7)
        handles = []
        for kind, data, col, face in (("sc", scal, c_sc, None), ("st", strm, c_st, "white")):
            for N in sorted(data):
                r = data[N]
                ln, er = at_ages(MARK_AGES, r["ages"], r["ln"]), at_ages(MARK_AGES, r["ages"], r["err"])
                S = np.exp(ln)
                yerr = np.vstack([S - np.exp(ln - er), np.exp(ln + er) - S])
                lab = (r"$s=0$" if kind == "sc" else r"$\beta_i=0.3$") + rf", ${N}^3$"
                h = ax[1].errorbar(MARK_AGES + OFFSET[(kind, N)], S, yerr=yerr, fmt=MARKER[N], color=col, ms=3.5,
                                   mfc=face if face else col, mew=0.8, elinewidth=0.6, capsize=0, label=lab, zorder=3)
                handles.append(h)
        ax[0].set_xlim(0, A)
        ax[0].set_ylim(0, 0.8)
        ax[0].set_xlabel(r"$\vartheta/\tau_A$")
        ax[0].set_ylabel(r"$\gamma(\vartheta)\,\tau_A$")
        ax[0].legend(fontsize=7, frameon=False, loc="lower right")
        ax[1].set_yscale("log")
        ax[1].set_xlim(-0.15, A + 0.15)
        ax[1].set_ylim(0.15, 1.25)
        ax[1].set_yticks([0.2, 0.3, 0.5, 1.0])
        ax[1].set_yticklabels(["0.2", "0.3", "0.5", "1"])
        ax[1].minorticks_off()
        ax[1].set_xlabel(r"$\vartheta/\tau_A$")
        ax[1].set_ylabel(r"$S(\vartheta)$")
        ax[1].legend(handles=handles, fontsize=7, frameon=False, loc="lower left", ncol=1)
        fig.subplots_adjust(wspace=0.32)
        for a, lab in zip(ax, "ab"):
            a.text(0.0, 1.02, f"({lab})", transform=a.transAxes)
        return fig

    mode = FS.render(draw, "h1_age_tails", fcfg)
    print(f"wrote {FS.FIG_DIR / 'h1_age_tails'}.pdf/.png ({mode}) and {FS.DATA / 'h1_age_tails.json'}")
    print("fits (beta_i = 0.3, M = 64): N  g0  g1  t_c  (sig)  <gamma>_0-3 +- err  slope at 0")
    for N in sorted(fits):
        f = fits[N]
        s = f["sig_g0_g1_t_c"]
        print(f"  {N:4d}  {f['g0']:.3f}+-{s[0]:.3f}  {f['g1']:.3f}+-{s[1]:.3f}  {f['t_c']:.2f}+-{s[2]:.2f}  "
              f"{f['mean_gamma_0_3']:.4f}+-{f['mean_gamma_0_3_err']:.4f}  {f['slope_at_0']:.3f}  bound {f['fit_at_bound']}")
    print(f"  ref beta_i = 0.1: {ref['g0']:.3f} {ref['g1']:.3f} {ref['t_c']:.3f}  <gamma>_0-3 {ref['mean_gamma_0_3']:.4f}")
    for lab, d in (("scalar", out["scalar_tails"]), ("streaming", out["streaming_tails_beta0p3_M64"])):
        for N, e in d.items():
            print(f"  {lab:9s} {N:>4s}^3: <gamma> {e['mean_gamma_0_3']:.4f} +- {e['mean_gamma_0_3_err']:.4f}, "
                  f"S(0) {e['S_0']:.3f}, S(3) {e['S_3']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
