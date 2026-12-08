"""The streaming free energy's perpendicular survival by age, from forcing-off tails of P1's beta_i = 0.3 streaming
runs, against the s ~ 0 scalar's at the same N, with no map from Hermite moment m to age
(derivations/streaming-tails.md; check-in of 7 December (3), decision 1(c): r_dir is an open quantity).

In a tail the ensemble-mean losses of W = sum_m W(m), through the hyper-resistivity (D_perp, `acc_loss_eta` summed over
m) and the hypercollisions (D_nu, `acc_loss_nu`), give the total survival of free energy of age tau (tau_A),
S(tau) = [D_perp + D_nu](tau)/eps (step 6), and with C(tau) = D_nu(tau)/eps the perpendicular survival over ages 0..3,
    -ln S_perp(3) = -ln S(3) + int_0^3 dC/S          (step 9),
<gamma_perp> = -ln S_perp(3)/3, and r_dir = <gamma_sc>/<gamma_perp> (step 10).
The rates are averaged over bins of width 2 DD about each age on a grid of spacing 2 DD (one-sided at age 0), and the
integral is the sum of (C_{k+1} - C_k) over the mean of S at the two ends, on the ensemble sums.
  Route A': eps_eff = sum_i W_i(0) / (n T_st), with T_st = <W>/eps of the forced parent over its final 50 tau_A (pooled
            with its continuation's 50 tau_A when the tails start from both): each
            tail's own content at the switch-off as a control variate, as the scalar's route A'. The integral does not
            depend on T_st; -ln S(3) does, so T_st's block error enters <gamma_perp> as (dT_st/T_st)/3.
  Route A:  eps of the forced parent over its window; its block error enters as (d eps/eps)/3.
Each route is compared with the scalar's route of the same name in the scalar's tail_sink.json (code/tail_sink.py).
Errors: jackknife over blocks of --block adjacent tails ordered by start time. The interval of r_dir is r +- t s, with
s the two sides' errors in quadrature and t at the smaller side's blocks - 1 degrees of freedom, 95%: "differ" when it
excludes 1, otherwise the bound it sets on |r_dir - 1| (acceptance.yaml, age_sink_match).
Age by age: S_perp(a) and S(a) at a = 0.5, 1, ..., 3, and, given the scalar's tail folders with --scalar-runs, the
scalar's S_sc(a) = T_ps sum_i D_i(a) / sum_i W0_i(0) on the same bins.
Usage (from the repository root):
    uv run python studies/05-drain-time/code/stail_sink.py <parent run dir[,its continuation]> <scalar tail_sink.json> <out dir>
        [--block K] [--scalar-runs <dir with the scalar tails' run folders>] <tail run dir> [<tail run dir> ...]
Writes <out dir>/stail_sink.json and <out dir>/stail_sink.{pdf,png}.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

A = 3.0                     # tau_A: the ages compared (acceptance.yaml, age_sink_match)
DD = 0.05                   # tau_A: half-width of the bins the rates are averaged over (derivations/streaming-tails.md)
WINDOW = 50.0               # tau_A: the forced parent's window (acceptance.yaml, steady_state)
PARENT_BLOCKS = 5           # blocks of the parent's window for the errors of eps and T_st
PROFILE = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def load_ts(run_dir: Path) -> dict:
    z = np.load(run_dir / f"{run_dir.name}.npz")
    return {k[4:]: z[k] for k in z.files if k.startswith("ts__")}


def parent_rates(run_dirs: list[Path]) -> dict:
    """eps (injection into W) and T_st = <W>/eps over the final WINDOW tau_A of the forced parent, with block errors.
    The parent is one run folder, or a run and its continuation (the 64^3 M = 192 run and configs/fext_m192.yaml):
    then each folder's final WINDOW tau_A are pooled, which for the continuation spans the start times of all the
    tails, and each folder gives PARENT_BLOCKS blocks."""
    dt, inj, W, Dp, Dn, eb, tb = [], [], [], [], [], [], []
    for run_dir in run_dirs:
        ts = load_ts(run_dir)
        t = ts["t"]
        sel = t >= t[-1] - WINDOW
        d, i, w = ts["acc_sum_dt"][sel], ts["acc_inj_g"][sel], ts["pWm"][sel].sum(1)
        dt.append(d); inj.append(i); W.append(w)
        Dp.append(ts["acc_loss_eta"][sel].sum()); Dn.append(ts["acc_loss_nu"][sel].sum())
        edges = np.linspace(t[sel][0], t[sel][-1] + 1e-9, PARENT_BLOCKS + 1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = (t[sel] >= lo) & (t[sel] < hi)
            e = i[b].sum() / d[b].sum()
            eb.append(e)
            tb.append(np.sum(w[b] * d[b]) / d[b].sum() / e)
    dt, inj, W = np.concatenate(dt), np.concatenate(inj), np.concatenate(W)
    eps = float(inj.sum() / dt.sum())
    Wbar = float(np.sum(W * dt) / dt.sum())
    se = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x)))  # noqa: E731
    Dp, Dn = float(sum(Dp) / dt.sum()), float(sum(Dn) / dt.sum())
    return dict(eps=eps, eps_err=se(eb), T_st=Wbar / eps, T_st_err=se(tb), D_perp=Dp, D_nu=Dn, nu_share=Dn / (Dp + Dn))


def tail(run_dir: Path) -> dict:
    """Age, the loss rates through each sink over each sample interval (at the interval's closing sample), and W."""
    ts = load_ts(run_dir)
    t = ts["t"] - ts["t"][0]
    dt = np.where(ts["acc_sum_dt"] > 0, ts["acc_sum_dt"], np.nan)
    return dict(name=run_dir.name, t=t, Dp=ts["acc_loss_eta"].sum(1) / dt, Dn=ts["acc_loss_nu"].sum(1) / dt,
                W=ts["pWm"].sum(1), D0=ts["acc_loss_eta"][:, 0] / dt, W0=ts["pWm"][:, 0],
                errW=float(np.nansum(np.abs(ts["acc_err_W"][1:]))),
                lossW=float(np.nansum(ts["acc_loss_eta"][1:]) + np.nansum(ts["acc_loss_nu"][1:])))


def binned(s: dict, key: str, ages: np.ndarray) -> np.ndarray:
    """Mean of s[key] over the samples whose closing time lies within DD of each age (one-sided at age 0)."""
    t, x = s["t"][1:], s[key][1:]
    return np.array([np.nanmean(x[(t >= a - DD) & (t < a + DD)]) for a in ages])


def estimate(tails: list[dict], eps: float) -> dict:
    """Steps 6 and 9 on the ensemble mean of the given tails, with eps the normalising injection rate."""
    ages = np.round(np.arange(0.0, A + 1e-9, 2 * DD), 10)
    Dp = np.mean([binned(s, "Dp", ages) for s in tails], axis=0)
    Dn = np.mean([binned(s, "Dn", ages) for s in tails], axis=0)
    S, C = (Dp + Dn) / eps, Dn / eps
    Smid = 0.5 * (S[1:] + S[:-1])
    cum = np.concatenate([[0.0], np.cumsum(np.diff(C) / Smid)])        # int_0^a dC/S
    lnSperp = np.log(S) - cum                     # ln S_perp(a), with S(0) = 1 from the forced balance (step 9)
    ln_tot = np.log(S[-1])
    return dict(ages=ages, S=S, C=C, S_perp=np.exp(lnSperp), S0=float(S[0]), C0=float(C[0]),
                gamma_perp=float(-lnSperp[-1] / A), gamma_tot=float(-ln_tot / A), gamma_nu=float(-cum[-1] / A),
                S3=float(S[-1]))


def scalar_profile(root: Path, names: list[str], T_ps: float) -> np.ndarray:
    """The scalar's S_sc(a) = T_ps sum_i D_i(a) / sum_i W0_i(0) at the PROFILE ages, on the same bins, over the
    scalar tails its tail_sink.json lists, found by name under root."""
    found = {p.name: p for p in root.rglob("P1_*") if p.is_dir()}
    ss = [tail(found[n]) for n in names]
    ages = np.array(PROFILE)
    D = np.sum([binned(s, "D0", ages) for s in ss], axis=0)
    return T_ps * D / sum(float(s["W0"][0]) for s in ss)


def jackknife(blocks: list[list[dict]], fn) -> float:
    nb = len(blocks)
    vals = np.array([fn([s for j, b in enumerate(blocks) if j != k for s in b]) for k in range(nb)])
    return float(np.sqrt((nb - 1) / nb * np.sum((vals - vals.mean()) ** 2)))


def verdict(r: float, err: float, dof: int) -> dict:
    t = float(student_t.ppf(0.975, dof))
    lo, hi = r - t * err, r + t * err
    out = dict(t=t, dof=dof, interval=[lo, hi])
    if lo > 1 or hi < 1:
        out["outcome"] = "differ"
    else:
        out.update(outcome="bound", bound=max(1 - lo, hi - 1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("parent", help="the forced parent's run folder, or folders joined by commas (a run and its "
                    "continuation)")
    ap.add_argument("scalar_json", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--scalar-runs", type=Path, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    parents = [Path(x) for x in a.parent.split(",")]
    par = parent_rates(parents)
    tails = sorted((tail(r) for r in a.runs), key=lambda s: int(re.search(r"-t(\d+)_", s["name"]).group(1)))
    n = len(tails)
    blocks = [tails[k:k + a.block] for k in range(0, n, a.block)]
    sc = json.loads(a.scalar_json.read_text())
    sc_blocks = len(sc["tails"]) // int(sc["block"])
    dof = min(len(blocks), sc_blocks) - 1

    def eps_eff(ts: list[dict]) -> float:
        return sum(float(s["W"][0]) for s in ts) / (len(ts) * par["T_st"])

    routes = {}
    for name, norm, rel in (("A'", eps_eff, par["T_st_err"] / par["T_st"]),
                            ("A", lambda ts: par["eps"], par["eps_err"] / par["eps"])):
        est = estimate(tails, norm(tails))
        g = est["gamma_perp"]
        err = float(np.hypot(jackknife(blocks, lambda ts: estimate(ts, norm(ts))["gamma_perp"]), rel / A))
        gsc, esc = sc["routes"][name]["mean_gamma"], sc["routes"][name]["err"]
        r = gsc / g
        r_err = r * float(np.hypot(esc / gsc, err / g))
        routes[name] = dict(gamma_perp=g, err=err, gamma_tot=est["gamma_tot"], gamma_nu=est["gamma_nu"],
                            S0=est["S0"], C0=est["C0"], S3=est["S3"], gamma_sc=gsc, gamma_sc_err=esc,
                            r_dir=r, r_err=r_err, verdict=verdict(r, r_err, dof),
                            S_perp_profile={str(p): float(np.interp(p, est["ages"], est["S_perp"])) for p in PROFILE},
                            S_profile={str(p): float(np.interp(p, est["ages"], est["S"])) for p in PROFILE})
        if name == "A'":
            curve = est
    res = dict(parent=",".join(x.name for x in parents), parent_rates=par, block=a.block, blocks=len(blocks), tails=[s["name"] for s in tails],
               scalar_json=str(a.scalar_json), scalar_blocks=sc_blocks, dof=dof, routes=routes,
               budget_max_err_over_loss=max(s["errW"] / s["lossW"] for s in tails))
    if a.scalar_runs is not None:
        Ssc = scalar_profile(a.scalar_runs, sc["tails"], float(sc["T_ps"]))
        res["scalar_S_profile"] = {str(p): float(v) for p, v in zip(PROFILE, Ssc)}
        res["ratio_S_perp_over_S_sc"] = {str(p): routes["A'"]["S_perp_profile"][str(p)] / float(v)
                                         for p, v in zip(PROFILE, Ssc)}
    (a.out / "stail_sink.json").write_text(json.dumps(res, indent=1) + "\n")

    print(f"parent {res['parent']}: eps = {par['eps']:.4f} +- {par['eps_err']:.4f}, T_st = {par['T_st']:.3f} +- "
          f"{par['T_st_err']:.3f}, D_nu share {par['nu_share']:.3f}")
    print(f"{n} tails in {len(blocks)} blocks of {a.block}; scalar {sc_blocks} blocks; dof {dof}; "
          f"max |W error|/W loss {res['budget_max_err_over_loss']:.1e}")
    for name, v in routes.items():
        vd = v["verdict"]
        tail_txt = f"bound {vd['bound']:.3f}" if vd["outcome"] == "bound" else "differ"
        print(f"route {name}: S(0) = {v['S0']:.3f}, C(0) = {v['C0']:.3f}, S(3) = {v['S3']:.4f}; <gamma_tot> = "
              f"{v['gamma_tot']:.4f}, <gamma_nu> = {v['gamma_nu']:.4f}, <gamma_perp> = {v['gamma_perp']:.4f} +- "
              f"{v['err']:.4f}; <gamma_sc> = {v['gamma_sc']:.4f} +- {v['gamma_sc_err']:.4f}; r_dir = {v['r_dir']:.3f} "
              f"+- {v['r_err']:.3f}, 95% {vd['interval'][0]:.3f}-{vd['interval'][1]:.3f}: {tail_txt}")
    prof = routes["A'"]["S_perp_profile"]
    print("S_perp(a), route A': " + ", ".join(f"{p}: {prof[str(p)]:.3f}" for p in PROFILE))
    if "scalar_S_profile" in res:
        print("S_sc(a):             " + ", ".join(f"{p}: {res['scalar_S_profile'][str(p)]:.3f}" for p in PROFILE))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"text.usetex": True, "font.size": 10, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    ax.semilogy(curve["ages"], curve["S"], color="C0", label=r"$S$, both sinks")
    ax.semilogy(curve["ages"], curve["S_perp"], color="C1", label=r"$S_\perp$")
    if "scalar_S_profile" in res:
        ax.semilogy(PROFILE, list(res["scalar_S_profile"].values()), "o", color="C2", ms=3, label=r"$S_{\rm sc}$")
    ax.set_xlabel(r"age $a$ ($\tau_A$)")
    ax.set_ylabel(r"survival")
    ax.legend(frameon=False, fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(a.out / f"stail_sink.{ext}", dpi=200)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
