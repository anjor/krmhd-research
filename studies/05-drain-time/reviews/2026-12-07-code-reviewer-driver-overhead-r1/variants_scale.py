"""For each variant: restart fields and dt_steps differences, and the failing arrays' absolute differences against
their physical scale (acc_err_W, acc_err_Wm against the injected free energy per interval and W; acc_inj_A against
E_A; res_* against 1).  Usage: variants_scale.py <variants dir>"""
import sys, glob
import numpy as np
O = sys.argv[1]
def L(c):
    f = [x for x in glob.glob(f"{O}/{c}/*/*.npz") if x.endswith(x.split("/")[-2] + ".npz")][0]
    return np.load(f), np.load(glob.glob(f"{O}/{c}/*/restart.npz")[0])
for v in ("v1", "v2", "v3", "v4", "v5"):
    (a, ra), (b, rb) = L(f"ref_{v}"), L(f"new_{v}")
    fd = {k: float(np.abs(ra[k] - rb[k]).max() / max(np.abs(ra[k]).max(), 1e-300)) for k in ("zp", "zm")}
    fd["g0"] = float(np.abs(ra["g"][..., 0] - rb["g"][..., 0]).max() / max(np.abs(ra["g"][..., 0]).max(), 1e-300))
    dts = float(np.abs(a["dt_steps"] - b["dt_steps"]).max() / a["dt_steps"].max())
    W = float(np.abs(a["ts__pWm"].sum(-1)).max()); EA = float(np.abs(a["ts__E"]).max())
    eW = float(np.abs(a["ts__acc_err_W"] - b["ts__acc_err_W"]).max())
    eA = float(np.abs(a["ts__acc_inj_A"] - b["ts__acc_inj_A"]).max())
    print(f"{v}: fields {', '.join(f'{k} {x:.1e}' for k, x in fd.items())}; dt_steps {dts:.1e}; keys equal "
          f"{np.array_equal(ra['key_A'], rb['key_A']) and np.array_equal(ra['key_g'], rb['key_g'])}; "
          f"|d acc_err_W| {eW:.1e} vs W {W:.1e} (ratio {eW / max(W, 1e-300):.1e}), max|acc_err_W| {np.abs(a['ts__acc_err_W']).max():.1e}, "
          f"max|acc_inj_g| {np.abs(a['ts__acc_inj_g']).max():.1e}; |d acc_inj_A| {eA:.1e} vs E_A {EA:.1e}, max|acc_inj_A| {np.abs(a['ts__acc_inj_A']).max():.1e}; "
          f"res_fa {np.abs(a['res_fa'] - b['res_fa']).max():.1e} of {np.abs(a['res_fa']).max():.1e}")
