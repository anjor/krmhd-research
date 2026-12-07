"""Which arrays of the tail case differ most between the reference and the changed driver; and Hermitian symmetry of
the kx = 0 plane, the k = 0 entry and the forcing keys in the changed driver's final restart file.  Usage: inspect_tail.py <scratch>"""
import sys, glob
import numpy as np
D = sys.argv[1]
def load(c):
    f = [x for x in glob.glob(f"{D}/{c}/*/*.npz") if "/P1_" in x and x.endswith(x.split("/")[-2] + ".npz")][0]
    return np.load(f), np.load(glob.glob(f"{D}/{c}/*/restart.npz")[0])
for case in ("bound", "tail"):
    (a, ra), (b, rb) = load(f"ref_{case}"), load(f"new_{case}")
    rows = []
    for k in a.files:
        x, y = a[k], b[k]
        if x.dtype.kind not in "fc" or x.shape != y.shape: continue
        m = np.isfinite(x) & np.isfinite(y)
        if not m.any(): continue
        sc = max(np.abs(x[m]).max(), 1e-300); rows.append((np.abs(x[m] - y[m]).max() / sc, k))
    rows.sort(reverse=True)
    print(case, "largest:", [(k, f"{d:.1e}") for d, k in rows[:4]], "dt_steps identical:", np.array_equal(a["dt_steps"], b["dt_steps"]))
    for name in ("zp", "zm"):
        f = rb[name]; N = f.shape[0]
        p = f[:, :, 0]; partner = np.conj(p[(-np.arange(N)) % N][:, (-np.arange(N)) % N])
        print(f"  {name}: kx=0 plane non-Hermitian part / max {np.abs(p - partner).max() / np.abs(f).max():.1e}, imag k=0 {abs(f[0,0,0].imag):.1e}")
    g = rb["g"][..., 0]; p = g[:, :, 0]; partner = np.conj(p[(-np.arange(N)) % N][:, (-np.arange(N)) % N])
    print(f"  g0: kx=0 non-Hermitian / max {np.abs(p - partner).max() / max(np.abs(g).max(), 1e-300):.1e}; keys equal {np.array_equal(ra['key_A'], rb['key_A']) and np.array_equal(ra['key_g'], rb['key_g'])}")
