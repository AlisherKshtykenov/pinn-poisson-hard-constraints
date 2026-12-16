"""Conservative 5-point finite differences. Checks the forcing and the reference by grid refinement."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

PI = np.pi
TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"


def solve(n, case):
    """Solve on a grid with n intervals per side. k is taken at cell faces."""
    h = 1.0 / n
    t = np.linspace(0, 1, n + 1)[1:-1]  # interior nodes
    X, Z = np.meshgrid(t, t, indexing="ij")
    var = case == "var"

    def k(x, z):
        return 1 + x + z if var else np.ones_like(x)

    ke, kw = k(X + h / 2, Z), k(X - h / 2, Z)
    kn, ks = k(X, Z + h / 2), k(X, Z - h / 2)
    m = n - 1
    idx = np.arange(m * m).reshape(m, m)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [(ke + kw + kn + ks).ravel()]
    for coef, src, dst in (
        (ke[:-1, :], idx[:-1, :], idx[1:, :]),
        (kw[1:, :], idx[1:, :], idx[:-1, :]),
        (kn[:, :-1], idx[:, :-1], idx[:, 1:]),
        (ks[:, 1:], idx[:, 1:], idx[:, :-1]),
    ):
        rows.append(src.ravel())
        cols.append(dst.ravel())
        vals.append(-coef.ravel())
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))) / h**2

    u = np.sin(PI * X) * np.sin(PI * Z)
    f = 2 * PI**2 * k(X, Z) * u
    if var:
        f -= PI * (np.cos(PI * X) * np.sin(PI * Z) + np.sin(PI * X) * np.cos(PI * Z))
    uh = spsolve(A.tocsc(), f.ravel()).reshape(m, m)
    return uh, u


def main():
    rows = []
    for case in ("var", "const"):
        prev = None
        for n in (16, 32, 64, 128, 256):
            t0 = time.perf_counter()
            uh, u = solve(n, case)
            dt = time.perf_counter() - t0
            err = np.linalg.norm(uh - u) / np.linalg.norm(u)
            order = np.log2(prev / err) if prev else np.nan
            rows.append({"case": case, "n": n, "rel_l2": err, "order": order, "time_s": dt})
            prev = err
    df = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / "fdm_convergence.csv", index=False)
    print(df.to_string(index=False))
    assert df.order.dropna().between(1.9, 2.1).all(), "expected second-order convergence"


if __name__ == "__main__":
    main()
