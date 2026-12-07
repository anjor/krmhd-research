"""Reference driver (1f7de0e) vs changed driver on config variants the equivalence test does not run, compared with the
test's own compare(): v1 limit_every = recompute_every (no cheap limits), v2 limit_every 2 / recompute_every 5 on the
tail (cheap limits on alternate steps, Alfvenic limit binding), v3 Alfvenic forcing off and density forcing on (tail),
v4 isotropic Alfvenic generator (old forcing path, new full limits; tail), v5 both forcings off (tail).
Usage: variants.py <test scratch> <worktree scripts> <out>"""
import re, sys, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D, S, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(S))
import test_driver_equivalence as T
bound, tail = (D / "equiv_bound.yaml").read_text(), (D / "equiv_tail.yaml").read_text()
def sub(s, a, b):
    s2, k = re.subn(a, b, s, count=1); assert k == 1, a; return s2
def alf(s, a, b):
    i, j = s.index("\n  alfven:"), s.index("\n  density:")
    return s[:i] + sub(s[i:j], a, b) + s[j:]
def den(s, a, b):
    i = s.index("\n  density:"); j = s.index("\ninit:")
    return s[:i] + sub(s[i:j], a, b) + s[j:]
V = {
    "v1": sub(bound, r"  limit_every: \d+", "  limit_every: 4"),
    "v2": sub(sub(tail, r"  limit_every: \d+", "  limit_every: 2"), r"  recompute_every: \d+", "  recompute_every: 5"),
    "v3": den(alf(tail, r"\n    eps: [0-9.]+", "\n    eps: 0.0"), r"\n    eps: [0-9.]+", "\n    eps: 0.3"),
    "v4": alf(tail, r"\n    generator: \w+", "\n    generator: isotropic"),
    "v5": alf(tail, r"\n    eps: [0-9.]+", "\n    eps: 0.0"),
}
def go(name):
    cfg = OUT / f"{name}.yaml"
    cfg.write_text(sub(V[name], r"\nlabel: [^\n]*\n", f"\nlabel: var-{name}\n"))
    a = T.run(D / "ref" / T.SCRIPTS / "run_forced_turbulence.py", cfg, OUT / f"ref_{name}")
    b = T.run(S / "run_forced_turbulence.py", cfg, OUT / f"new_{name}")
    bad, worst = T.compare(a, b)
    return f"{name}: {'FAIL ' + str(bad[:5]) if bad else 'PASS'} ({len(a)} arrays, {len(a['dt_steps'])} steps, worst {worst:.1e})"
with ThreadPoolExecutor(5) as ex:
    for r in ex.map(go, sorted(V)):
        print(r, flush=True)
