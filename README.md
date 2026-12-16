# Hard vs soft boundary conditions in PINNs: heterogeneous Poisson equation

![Python](https://img.shields.io/badge/python-3.12%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![License](https://img.shields.io/badge/license-MIT-green)

[Русская версия](README.ru.md) · [Defence guide (RU)](defense/GUIDE.ru.md) · [Slides](defense/slides.pdf) · [Report PDF](defense/report.pdf) · [Полный отчёт](REPORT.ru.md) · [Notebook](notebooks/pinn_poisson.ipynb)

The problem is stationary heat transfer in a non-uniform material:

```
-div(k grad u) = f  on [0,1]^2,   u = 0 on the boundary,   k = 1 + x + z
u*(x, z) = sin(pi x) sin(pi z)    (manufactured solution)
```

Two PINNs share the network (4 x 64, tanh, 12 737 parameters), the collocation points and the Adam budget.

- The soft PINN adds `lambda_b * mean(u^2)` on the boundary to the loss.
- The hard PINN uses `u = x(1-x) z(1-z) N(x, z)`, so the boundary condition is exact.

## Results

Mean of 3 seeds, 5000 Adam steps.

| k | model | relative L2 at step 5000 | relative L2, median of last 1000 steps | max boundary error |
|---|---|---|---|---|
| 1+x+z | soft, λ_b=1 | 9.5e-2 | 9.6e-2 | 0.18 |
| 1+x+z | soft, λ_b=10 | 2.4e-2 | 3.0e-2 | 0.056 |
| 1+x+z | soft, λ_b=100 | 1.0e-2 | 4.1e-3 | 0.012 |
| 1+x+z | hard | **7.4e-4** | **3.5e-5** | **0** |
| 1 | soft, λ_b=1 | 4.8e-2 | 5.9e-2 | 0.12 |
| 1 | hard | **3.8e-4** | **2.6e-5** | **0** |

![convergence](results/figures/convergence.png)

- Exact boundary enforcement lowers the final error by two orders of magnitude against λ_b=1, at the same training cost.
- With λ_b=1 the soft PINN error comes almost entirely from its boundary error. A finite-difference lift of that boundary error reproduces it (`results/tables/boundary_lift.csv`).
- A larger λ_b helps, but it needs tuning and depends on the seed.
- The hard PINN error has spikes at a fixed learning rate. This is why the table also reports a median.

![fields](results/figures/fields_var.png)
![boundary](results/figures/boundary_error.png)

## Run

```bash
uv sync
uv run python src/fdm.py            # finite-difference check, second order
uv run python src/train.py          # 18 runs, about 30 min on a laptop CPU
uv run python src/figures.py        # tables and figures
uv run python src/boundary_lift.py  # error decomposition
```

`train.py` skips runs that already exist. Delete `results/runs` to train from scratch.

## Related

- [pinn-heat-equation](https://github.com/AlisherKshtykenov/pinn-heat-equation): forward and inverse PINNs for the heat equation
- [xpinn-material-interface](https://github.com/AlisherKshtykenov/xpinn-material-interface): domain decomposition for a material interface
