"""Reviewer, round 2: can the m64 case see a 1% error in the hypercollision rate nu or in Lambda, on P1's real
M = 64 state? One v0.9.2 run per plant of the check's own m64.yaml (10 steps from snap_003), compared with the
check's v0.8.1 forced run (old_m64/restart.npz) by the check's own norm. Usage: plant_m64.py <check scratch folder> <plant>"""
import re, subprocess, sys
from pathlib import Path
import numpy as np

tmp, plant = Path(sys.argv[1]), sys.argv[2]
NEW = "/private/tmp/claude-501/s/921319572661/scratchpad/venv092/bin/python"
DRIVER = Path("/var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.qFXacOczU4/krmhd-v092/paper/phase-velocity-slices/scripts/run_forced_turbulence.py")
here = Path(__file__).resolve().parent / "runs" / plant
here.mkdir(parents=True, exist_ok=True)
s = (tmp / "m64.yaml").read_text()
subs = {"nu": (r"\n  nu: (.+)\n", lambda m: f"\n  nu: '1.01*({m.group(1).strip(chr(39)+chr(34))})'\n"),
        "Lambda": (r"\n  Lambda: (.+)\n", lambda m: f"\n  Lambda: '1.01*({m.group(1).strip(chr(39)+chr(34))})'\n"),
        "none": (r"$^", lambda m: "")}
pat, rep = subs[plant]
t, n = re.subn(pat, rep, s, count=1)
assert n == 1 or plant == "none", (plant, n)
cfg = here / "m64.yaml"; cfg.write_text(t)
print([l for l in t.splitlines() if re.match(r"\s+(nu|Lambda):", l)])
p = subprocess.run([NEW, str(DRIVER), str(cfg), "--base", str(here)], capture_output=True, text=True)
assert p.returncode == 0, p.stderr[-3000:]
d = max((x for x in here.iterdir() if x.is_dir()), key=lambda x: x.stat().st_mtime)
od = next(x for x in (tmp / "old_m64").iterdir() if x.is_dir())
with np.load(d / "restart.npz") as B, np.load(od / "restart.npz") as A:
    for k in ("zp", "zm", "g"):
        print(plant, k, float(np.linalg.norm(B[k] - A[k]) / np.linalg.norm(A[k])))
