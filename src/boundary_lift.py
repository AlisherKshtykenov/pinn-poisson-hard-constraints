"""Is the soft-PINN error explained by its boundary error alone?

Solve -div(k grad w) = 0 with w = u_theta on the boundary and compare w with u_theta - u*.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [("soft1", "var"), ("soft10", "var"), ("soft100", "var"), ("soft1", "const")]


def harmonic_lift(boundary, case):
    """Conservative 5-point solve with Dirichlet data taken from the edges of `boundary`."""
    n = boundary.shape[0] - 1
    t = np.linspace(0, 1, n + 1)
    m = n - 1
    idx = np.arange(m * m).reshape(m, m)
    X, Z = np.meshgrid(t[1:-1], t[1:-1], indexing="ij")
    h = 1.0 / n
    k = (lambda x, z: 1 + x + z) if case == "var" else (lambda x, z: np.ones_like(x))
    faces = {
        "e": k(X + h / 2, Z), "w": k(X - h / 2, Z),
        "n": k(X, Z + h / 2), "s": k(X, Z - h / 2),
    }
    rhs = np.zeros((m, m))
    rhs[-1, :] += faces["e"][-1, :] * boundary[-1, 1:-1]
    rhs[0, :] += faces["w"][0, :] * boundary[0, 1:-1]
    rhs[:, -1] += faces["n"][:, -1] * boundary[1:-1, -1]
    rhs[:, 0] += faces["s"][:, 0] * boundary[1:-1, 0]
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [sum(faces.values()).ravel()]
    for key, src, dst, cut in (
        ("e", idx[:-1], idx[1:], np.s_[:-1, :]),
        ("w", idx[1:], idx[:-1], np.s_[1:, :]),
        ("n", idx[:, :-1], idx[:, 1:], np.s_[:, :-1]),
        ("s", idx[:, 1:], idx[:, :-1], np.s_[:, 1:]),
    ):
        rows.append(src.ravel())
        cols.append(dst.ravel())
        vals.append(-faces[key][cut].ravel())
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))
    return spsolve(A, rhs.ravel()).reshape(m, m)


def main():
    t = np.linspace(0, 1, 201)
    X, Z = np.meshgrid(t, t, indexing="ij")
    exact = np.sin(np.pi * X) * np.sin(np.pi * Z)
    rows = []
    for tag, case in CONFIGS:
        for seed in (0, 1, 2):
            u = np.load(ROOT / "results" / "runs" / f"{tag}_{case}_s{seed}.npy").astype(float)
            err = (u - exact)[1:-1, 1:-1]
            rest = err - harmonic_lift(u, case)
            rows.append({
                "run": f"{tag}_{case}_s{seed}",
                "error_norm": np.linalg.norm(err),
                "unexplained_share": np.linalg.norm(rest) / np.linalg.norm(err),
            })
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "tables" / "boundary_lift.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
