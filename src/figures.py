"""Tables and figures from results/runs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from train import PINN

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
COLORS = {"soft": "#c2410c", "hard": "#1d4ed8"}
CASE_NAME = {"var": "k = 1 + x + z", "const": "k = 1"}


def load():
    rows, hist = [], {}
    for p in sorted(RUNS.glob("*.json")):
        d = json.loads(p.read_text())
        h = pd.DataFrame(d["history"])
        tail = h[h.step >= h.step.max() - 1000].rel_l2.median()  # robust to Adam spikes
        rows.append(d["metrics"] | {"run": p.stem, "rel_l2_tail": tail})
        hist[p.stem] = h
    return pd.DataFrame(rows), hist


def label(method, lam):
    return "hard" if method == "hard" else f"soft (λ_b={lam:g})"


def tables(df):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / "all_runs.csv", index=False)
    cols = ["rel_l2", "rel_l2_tail", "rmse", "max_abs", "residual_mse", "bc_max", "bc_rmse", "train_time_s"]
    g = df.fillna({"lambda_b": 0}).groupby(["case", "method", "lambda_b"])
    summary = g[cols].agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary["params"] = g.params.first()
    summary.reset_index().to_csv(TAB / "summary.csv", index=False)
    return summary


def convergence(hist):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, case in zip(axes, ("var", "const")):
        for method, tag in (("soft", "soft1"), ("hard", "hard")):
            h = [hist[f"{tag}_{case}_s{s}"] for s in (0, 1, 2)]
            y = np.stack([x.rel_l2 for x in h])
            ax.semilogy(h[0].step, np.exp(np.log(y).mean(0)), color=COLORS[method], label=method)
            ax.fill_between(h[0].step, y.min(0), y.max(0), color=COLORS[method], alpha=0.2, lw=0)
        ax.set(title=CASE_NAME[case], xlabel="Adam step")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("relative L2 error")
    axes[0].legend()
    save(fig, "convergence")


def fields():
    t = np.linspace(0, 1, 201)
    X, Z = np.meshgrid(t, t, indexing="ij")
    u = np.sin(np.pi * X) * np.sin(np.pi * Z)
    for case in ("var", "const"):
        preds = {m: np.load(RUNS / f"{tag}_{case}_s0.npy") for m, tag in (("soft", "soft1"), ("hard", "hard"))}
        vmax = max(np.abs(p - u).max() for p in preds.values())
        fig, axes = plt.subplots(2, 3, figsize=(10, 6), constrained_layout=True)
        for row, (m, p) in zip(axes, preds.items()):
            for ax, val, title, kw in (
                (row[0], u, "reference u*", {"cmap": "viridis"}),
                (row[1], p, f"{m} PINN", {"cmap": "viridis"}),
                (row[2], np.abs(p - u), f"{m}: |error|", {"cmap": "magma", "vmin": 0, "vmax": vmax}),
            ):
                im = ax.pcolormesh(X, Z, val, shading="auto", rasterized=True, **kw)
                ax.set(title=title, xlabel="x", ylabel="z", aspect="equal")
                fig.colorbar(im, ax=ax, shrink=0.85)
        fig.suptitle(f"{CASE_NAME[case]}, seed 0")
        save(fig, f"fields_{case}")


def boundary():
    s = torch.linspace(0, 1, 401).reshape(-1, 1)
    o, one = torch.zeros_like(s), torch.ones_like(s)
    edges = {"x = 0": (o, s), "x = 1": (one, s), "z = 0": (s, o), "z = 1": (s, one)}
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True, constrained_layout=True)
    for method, tag, lam in (("soft", "soft1", "1"), ("soft", "soft10", "10"), ("soft", "soft100", "100"), ("hard", "hard", "")):
        model = PINN(hard=method == "hard")
        model.load_state_dict(torch.load(RUNS / f"{tag}_var_s0.pt", weights_only=True))
        style = {"1": "-", "10": "--", "100": ":", "": "-"}[lam]
        for ax, (name, (x, z)) in zip(axes, edges.items()):
            with torch.no_grad():
                ax.plot(s, model(x, z), style, color=COLORS[method], label=label(method, float(lam or 0)))
            ax.set_title(name)
    axes[0].set_ylabel("u on the boundary (exact: 0)")
    axes[0].legend(fontsize=8)
    save(fig, "boundary_error")


def weight_sweep(df):
    d = df[df.case == "var"].copy()
    d["name"] = [label(m, l) for m, l in zip(d.method, d.lambda_b)]
    order = ["soft (λ_b=1)", "soft (λ_b=10)", "soft (λ_b=100)", "hard"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), constrained_layout=True)
    for ax, col, title in zip(axes, ("rel_l2", "bc_rmse"), ("relative L2 error", "boundary RMSE")):
        for i, name in enumerate(order):
            v = d[d.name == name][col].to_numpy()
            c = COLORS["hard" if name == "hard" else "soft"]
            ax.scatter([i] * len(v), v, color=c)
            if col == "bc_rmse" and name == "hard":
                ax.text(i, 0.05, "exactly 0", transform=ax.get_xaxis_transform(), ha="center", color=c)
        ax.set_yscale("log")
        ax.set_xticks(range(4), order, fontsize=8)
        ax.set_xlim(-0.5, 3.5)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    save(fig, "boundary_weight")


def fdm():
    d = pd.read_csv(TAB / "fdm_convergence.csv")
    fig, ax = plt.subplots(figsize=(5, 3.2), constrained_layout=True)
    for case, g in d.groupby("case"):
        style = "o-" if case == "const" else "x--"  # the two curves overlap
        ax.loglog(1 / g.n, g.rel_l2, style, ms=8, label=CASE_NAME[case])
    h = 1 / d.n.unique()
    ax.loglog(h, 2 * h**2, "k--", lw=1, label="slope 2")
    ax.set(xlabel="h", ylabel="relative L2 error", title="Finite-difference check")
    ax.set_xticks(h, [f"1/{n}" for n in d.n.unique()])
    ax.minorticks_off()
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "fdm_convergence")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    df, hist = load()
    summary = tables(df)
    convergence(hist)
    fields()
    boundary()
    weight_sweep(df)
    fdm()
    print(summary[["rel_l2_mean", "rel_l2_std", "bc_max_mean", "residual_mse_mean", "train_time_s_mean"]].to_string())


if __name__ == "__main__":
    main()
