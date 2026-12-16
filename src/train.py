"""Train soft- and hard-boundary PINNs. Finished runs are skipped.

uv run python src/train.py            # all runs
uv run python src/train.py --smoke    # 200-step timing check
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from problem import exact, residual

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
N_INTERIOR, N_PER_EDGE, STEPS, LR = 4000, 200, 5000, 1e-3
SEEDS = (0, 1, 2)


class PINN(nn.Module):
    def __init__(self, hard, width=64, depth=4):
        super().__init__()
        self.hard = hard
        layers, n_in = [], 2
        for _ in range(depth):
            layers += [nn.Linear(n_in, width), nn.Tanh()]
            n_in = width
        layers.append(nn.Linear(n_in, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, z):
        out = self.net(torch.cat([x, z], dim=1))
        if self.hard:
            out = x * (1 - x) * z * (1 - z) * out
        return out


def sample_points(seed):
    g = torch.Generator().manual_seed(1000 + seed)
    interior = torch.rand(N_INTERIOR, 2, generator=g)
    s = torch.rand(4, N_PER_EDGE, 1, generator=g)
    zero, one = torch.zeros(N_PER_EDGE, 1), torch.ones(N_PER_EDGE, 1)
    xb = torch.cat([zero, one, s[2], s[3]])
    zb = torch.cat([s[0], s[1], zero, one])
    return interior[:, :1], interior[:, 1:], xb, zb


def grid(n):
    t = torch.linspace(0, 1, n)
    x, z = torch.meshgrid(t, t, indexing="ij")
    return x.reshape(-1, 1), z.reshape(-1, 1)


def boundary_points(n=1001):
    t = torch.linspace(0, 1, n).reshape(-1, 1)
    zero, one = torch.zeros_like(t), torch.ones_like(t)
    return torch.cat([zero, one, t, t]), torch.cat([t, t, zero, one])


def evaluate(model, case):
    x, z = grid(201)  # independent of the training points
    with torch.no_grad():
        err = model(x, z) - exact(x, z)
        xb, zb = boundary_points()
        ub = model(xb, zb)
    r = residual(model, x, z, case, create_graph=False).detach()
    return {
        "rel_l2": (err.norm() / exact(x, z).norm()).item(),
        "rmse": err.pow(2).mean().sqrt().item(),
        "max_abs": err.abs().max().item(),
        "residual_mse": r.pow(2).mean().item(),
        "bc_max": ub.abs().max().item(),
        "bc_rmse": ub.pow(2).mean().sqrt().item(),
    }


def train(method, case, lambda_b, seed, steps=STEPS):
    torch.manual_seed(seed)
    model = PINN(hard=method == "hard")
    x, z, xb, zb = sample_points(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    xg, zg = grid(101)
    ug = exact(xg, zg)
    history, train_time = [], 0.0
    for step in range(steps + 1):
        if step % 100 == 0:  # monitoring is excluded from train_time
            with torch.no_grad():
                rel = ((model(xg, zg) - ug).norm() / ug.norm()).item()
                bc = model(xb, zb).pow(2).mean().item()
            history.append({"step": step, "time": train_time, "rel_l2": rel, "bc_mse": bc})
        if step == steps:
            break
        t0 = time.perf_counter()
        opt.zero_grad()
        loss_r = residual(model, x, z, case).pow(2).mean()
        loss = loss_r
        if method == "soft":
            loss = loss + lambda_b * model(xb, zb).pow(2).mean()
        loss.backward()
        opt.step()
        train_time += time.perf_counter() - t0
        if step % 100 == 0:
            history[-1].update(loss=loss.item(), loss_r=loss_r.item())
    metrics = evaluate(model, case)
    metrics.update(
        method=method,
        case=case,
        lambda_b=lambda_b if method == "soft" else None,
        seed=seed,
        steps=steps,
        train_time_s=train_time,
        params=sum(p.numel() for p in model.parameters()),
        hardware=f"{platform.machine()} CPU, {torch.get_num_threads()} threads",
    )
    return model, metrics, history


def run_name(method, case, lambda_b, seed):
    tag = f"soft{lambda_b:g}" if method == "soft" else "hard"
    return f"{tag}_{case}_s{seed}"


def configs():
    for seed in SEEDS:
        for case in ("var", "const"):
            yield "soft", case, 1.0, seed
            yield "hard", case, 0.0, seed
        for lam in (10.0, 100.0):  # boundary-weight sensitivity of the soft PINN
            yield "soft", "var", lam, seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=1e9)
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.smoke:
        for method in ("soft", "hard"):
            _, m, _ = train(method, "var", 1.0, 0, steps=200)
            print(method, f"{m['train_time_s']:.1f}s", f"rel_l2={m['rel_l2']:.3f}")
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    start, last = time.time(), 0.0
    for cfg in configs():
        name = run_name(*cfg)
        if (RUNS / f"{name}.json").exists():
            continue
        if time.time() - start + last * 1.3 > args.max_seconds:
            print("time limit, run again to continue")
            return
        t0 = time.time()
        model, metrics, history = train(*cfg)
        torch.save(model.state_dict(), RUNS / f"{name}.pt")
        with torch.no_grad():
            x, z = grid(201)
            np.save(RUNS / f"{name}.npy", model(x, z).reshape(201, 201).numpy())
        (RUNS / f"{name}.json").write_text(json.dumps({"metrics": metrics, "history": history}))
        last = time.time() - t0
        print(f"{name}: rel_l2={metrics['rel_l2']:.2e} bc_max={metrics['bc_max']:.2e} {last:.0f}s", flush=True)
    print("all runs done")


if __name__ == "__main__":
    main()
