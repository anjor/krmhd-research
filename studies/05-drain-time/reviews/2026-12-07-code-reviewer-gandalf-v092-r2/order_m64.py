"""Reviewer, round 2: the time-stepping order of v0.8.1 on the check's m64 case (unforced, 10 steps from snap_003),
from dt, dt/2 (the check's old_m64-free and old_m64-free-half) and dt/4 (run here), to judge R = 2 d(dt/2, dt).
Usage: order_m64.py <check scratch folder>"""
import subprocess, sys
from pathlib import Path
import numpy as np
import yaml

tmp = Path(sys.argv[1])
OLD = "/var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.qFXacOczU4/krmhd-v092/.venv/bin/python"
DRIVER = "/var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.qFXacOczU4/krmhd-v092/paper/phase-velocity-slices/scripts/run_forced_turbulence.py"
here = Path(__file__).resolve().parent / "runs" / "quarter"
here.mkdir(parents=True, exist_ok=True)
c = yaml.safe_load((tmp / "m64-free-half.yaml").read_text())
for k in ("dt_max", "safety", "safety_alfven"):
    c["time"][k] = float(c["time"][k]) / 2
c["label"] = "xver-m64-free-quarter"
(here / "q.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
p = subprocess.run([OLD, DRIVER, str(here / "q.yaml"), "--base", str(here)], capture_output=True, text=True)
assert p.returncode == 0, p.stderr[-3000:]
def load(base):
    d = max((x for x in base.iterdir() if x.is_dir()), key=lambda x: x.stat().st_mtime)
    with np.load(d / "restart.npz") as z:
        return {k: np.asarray(z[k]) for k in ("zp", "zm", "g", "t")}
A, Ah, Aq = load(tmp / "old_m64-free"), load(tmp / "old_m64-free-half"), load(here)
print("t", A["t"], Ah["t"], Aq["t"])
for k in ("zp", "zm", "g"):
    d1 = np.linalg.norm(Ah[k] - A[k]) / np.linalg.norm(A[k]); d2 = np.linalg.norm(Aq[k] - Ah[k]) / np.linalg.norm(A[k])
    p_ = np.log2(d1 / d2)
    print(f"{k}: d(dt/2,dt) {d1:.3e}  d(dt/4,dt/2) {d2:.3e}  order {p_:.2f}  R=2d {2*d1:.2e}  "
          f"R at measured order {d1 * 2**p_ / (2**p_ - 1):.2e}  error of dt run vs dt/4 extrapolated {np.linalg.norm(A[k]-Aq[k])/np.linalg.norm(A[k]):.2e}")
