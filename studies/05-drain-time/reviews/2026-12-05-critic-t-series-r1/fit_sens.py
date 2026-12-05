"""Critic: step-8 fits and N=512 predictions under other error sets (block-count choice, uniform)."""
import numpy as np
Ns = np.array([64., 96., 128., 256.]); import sys; y = np.array([float(sys.argv[1]) if len(sys.argv) > 1 else 13.152106, 16.442698, 18.419514, 24.622671])
sets = {"given(nb=4)": [0.276, 0.604, 0.643, 0.616], "nb=8": [0.453, 0.737, 0.607, 0.793],
        "nb=10": [0.474, 0.555, 0.482, 0.577], "uniform 0.6": [0.6] * 4}
for lab, s in sets.items():
    s = np.array(s); row = lab + ":"
    for name, col, x5 in (("log", np.log(Ns / 64), np.log(8.0)), ("level", -(Ns / 64) ** (-2 / 3), -(8.0) ** (-2 / 3))):
        X = np.vstack([np.ones(4), col]).T / s[:, None]
        cov = np.linalg.inv(X.T @ X); c = cov @ X.T @ (y / s)
        chi2 = float(np.sum((X @ c - y / s) ** 2)); v = np.array([1, x5])
        row += f"  {name} {v@c:.2f}+-{np.sqrt(v@cov@v):.2f} chi2 {chi2:.2f}"
    print(row)
