"""Build and execute notebooks/pinn_poisson.ipynb from saved results."""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def show(name):
    return code(f'display(Image("../results/figures/{name}.png", width=950))')


cells = [
    md("# PINN for a heterogeneous Poisson equation\n\n2026-12-16. Question: does exact boundary enforcement improve elliptic PINNs?\n\n"
       "$-\\nabla\\cdot(k\\nabla u)=f$ on $[0,1]^2$, $u=0$ on the boundary, $k=1+x+z$, $u_*=\\sin\\pi x\\,\\sin\\pi z$.\n\n"
       "Product rule: $-(k\\,\\Delta u+\\nabla k\\cdot\\nabla u)=f$, so\n"
       "$f=2\\pi^2 k\\,u_*-\\pi(\\cos\\pi x\\sin\\pi z+\\sin\\pi x\\cos\\pi z)$. For $k=1$: $f=2\\pi^2u_*$."),
    md("## 1. Setup and code"),
    code("import sys, inspect\nsys.path.append('../src')\nimport numpy as np, pandas as pd, torch\nfrom IPython.display import Image, display\n"
         "import problem, train, fdm\nprint(torch.__version__)"),
    code("print(inspect.getsource(problem.forcing)); print(inspect.getsource(problem.residual)); print(inspect.getsource(train.PINN))"),
    md("## 2. Data preview: collocation points and forcing"),
    code("x, z, xb, zb = train.sample_points(0)\nprint('interior', tuple(x.shape), 'boundary', tuple(xb.shape))\n"
         "pd.DataFrame({'x': x[:5,0], 'z': z[:5,0], 'k': problem.k_fn(x,z,'var')[:5,0], 'f': problem.forcing(x,z,'var')[:5,0], 'u*': problem.exact(x,z)[:5,0]})"),
    code("import matplotlib.pyplot as plt\nxg, zg = train.grid(101)\nfig, ax = plt.subplots(1, 3, figsize=(12, 3.4))\n"
         "for a, v, t in zip(ax[:2], (problem.exact(xg,zg), problem.forcing(xg,zg,'var')), ('u*', 'f')):\n"
         "    im = a.pcolormesh(xg.reshape(101,101), zg.reshape(101,101), v.reshape(101,101), shading='auto'); a.set_title(t); fig.colorbar(im, ax=a)\n"
         "ax[2].scatter(x[:800], z[:800], s=2); ax[2].scatter(xb, zb, s=2); ax[2].set_title('points (subset)'); plt.show()"),
    md("## 3. Reference check: finite differences\nExpected: second order."),
    code("pd.read_csv('../results/tables/fdm_convergence.csv')"), show("fdm_convergence"),
    md("The error falls four times per grid halving, so the forcing is consistent with $u_*$."),
    md("## 4. Training\n18 runs: soft and hard PINN, two coefficients, three seeds, plus $\\lambda_b\\in\\{10,100\\}$. Command: `python src/train.py`."),
    code("runs = pd.read_csv('../results/tables/all_runs.csv')\nruns[['run','rel_l2','rel_l2_tail','rmse','max_abs','residual_mse','bc_max','train_time_s','params']]"),
    code("pd.read_csv('../results/tables/summary.csv').T"),
    md("## 5. Exact boundary check"),
    code("xb, zb = train.boundary_points()\nfor case in ('var', 'const'):\n    for seed in train.SEEDS:\n"
         "        m = train.PINN(hard=True); m.load_state_dict(torch.load(f'../results/runs/hard_{case}_s{seed}.pt', weights_only=True))\n"
         "        with torch.no_grad(): v = m(xb, zb).abs().max().item()\n        print(case, seed, v); assert v == 0.0"),
    md("The hard model is exactly zero on all four edges."),
    md("## 6. Convergence, fields, boundary"), show("convergence"), show("fields_var"), show("fields_const"), show("boundary_error"), show("boundary_weight"),
    md("The hard model converges far faster. A larger $\\lambda_b$ narrows the gap but does not close it. Spikes come from Adam at a fixed step."),
    md("## 7. Why the soft model is wrong\nLift the boundary error into the domain with $-\\nabla\\cdot(k\\nabla w)=0$ and compare $w$ with the true error."),
    code("pd.read_csv('../results/tables/boundary_lift.csv')"),
    md("For $\\lambda_b=1$ the boundary error explains most of the solution error."),
    md("## 8. Conclusion\nExact enforcement helps here: zero boundary error, faster convergence, about two orders lower error, same cost. "
       "Limits: smooth low-frequency solution, square domain, zero boundary data, three seeds, fixed learning rate."),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=300, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks" / "pinn_poisson.ipynb")
print("notebook ok")
