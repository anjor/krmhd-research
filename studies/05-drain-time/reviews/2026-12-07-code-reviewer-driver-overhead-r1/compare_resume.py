"""The changed driver paused after every step and resumed (resume_chain.sh) vs the reference driver's uninterrupted
run of the same config, with the equivalence test's compare() and the restart fields.  Usage: compare_resume.py <scripts> <ref run base> <chain base>"""
import sys, glob
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import numpy as np
import test_driver_equivalence as T
def load(base):
    d = next(x for x in Path(base).iterdir() if x.is_dir())
    out = dict(np.load(d / f"{d.name}.npz"))
    out.update({f"restart__{k}": (np.asarray(v, float) if v.dtype.kind in "ui" else v) for k, v in np.load(d / "restart.npz").items()})
    return out
a, b = load(sys.argv[2]), load(sys.argv[3])
bad, worst = T.compare(a, b)
print("resume chain vs uninterrupted reference:", "FAIL " + str(bad[:6]) if bad else "PASS", f"worst {worst:.1e}, steps {len(a['dt_steps'])} vs {len(b['dt_steps'])}")
for k in ("restart__zp", "restart__zm", "restart__g", "dt_steps"):
    print(k, float(np.abs(a[k] - b[k]).max() / np.abs(a[k]).max()))
print("keys equal", np.array_equal(a["restart__key_A"], b["restart__key_A"]) and np.array_equal(a["restart__key_g"], b["restart__key_g"]))
