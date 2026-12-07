"""Copy the changed scripts and configs into <out>/paper/phase-velocity-slices and apply one mutation to the driver
or h1lib, to see whether test_driver_equivalence.py catches it.  Usage: make_mutant.py <worktree> <out> <name>."""
import shutil, sys
from pathlib import Path
src, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
for sub in ("scripts", "configs"):
    shutil.copytree(src / "paper/phase-velocity-slices" / sub, out / "paper/phase-velocity-slices" / sub,
                    ignore=shutil.ignore_patterns("__pycache__"))
d = out / "paper/phase-velocity-slices/scripts/run_forced_turbulence.py"
h = out / "paper/phase-velocity-slices/scripts/h1lib.py"
MUT = {
    # cheap limits for the next step taken on the pre-forcing state
    "prestate": (d, "            EA1, pW1, lA, le, ln = post(zp_, zm_, g_, dt_)\n",
                 "            EA1, pW1, lA, le, ln = post(zp_, zm_, g_, dt_)\n            zp0, zm0 = zp_, zm_\n",
                 "V, vp = fast(zp_, zm_) if with_limits", "V, vp = fast(zp0, zm0) if with_limits"),
    # full limits on the unrefined grid (maxima slightly low)
    "pad1": (d, "full = H.make_fast_limits(box, s, umax, pad=2)", "full = H.make_fast_limits(box, s, umax, pad=1)"),
    # real and imaginary draws swapped
    "swapdraw": (h, "            key, ka, kb = jax.random.split(key, 3)", "            key, kb, ka = jax.random.split(key, 3)"),
}[name]
f = MUT[0]
s = f.read_text()
pairs = MUT[1:]
for a, b in zip(pairs[::2], pairs[1::2]):
    assert s.count(a) == 1, a
    s = s.replace(a, b)
f.write_text(s)
print("mutant", name, "written to", out)
