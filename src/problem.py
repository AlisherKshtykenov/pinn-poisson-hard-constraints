"""-div(k grad u) = f on [0,1]^2, u = 0 on the boundary, u* = sin(pi x) sin(pi z)."""

import math

import torch

PI = math.pi
CASES = ("var", "const")  # k = 1 + x + z  |  k = 1


def k_fn(x, z, case):
    return 1.0 + x + z if case == "var" else torch.ones_like(x)


def exact(x, z):
    return torch.sin(PI * x) * torch.sin(PI * z)


def forcing(x, z, case):
    """f = -(grad k . grad u* + k laplace u*)."""
    f = 2.0 * PI**2 * k_fn(x, z, case) * exact(x, z)
    if case == "var":  # grad k = (1, 1)
        f = f - PI * (
            torch.cos(PI * x) * torch.sin(PI * z) + torch.sin(PI * x) * torch.cos(PI * z)
        )
    return f


def residual(model, x, z, case, create_graph=True):
    """r = -(k (u_xx + u_zz) + k_x u_x + k_z u_z) - f, derivatives by autograd."""
    x = x.detach().requires_grad_(True)
    z = z.detach().requires_grad_(True)
    u = model(x, z)
    u_x, u_z = torch.autograd.grad(u.sum(), (x, z), create_graph=True)
    (u_xx,) = torch.autograd.grad(u_x.sum(), x, create_graph=create_graph, retain_graph=True)
    (u_zz,) = torch.autograd.grad(u_z.sum(), z, create_graph=create_graph)
    k = k_fn(x, z, case)
    grad_k_term = u_x + u_z if case == "var" else 0.0
    return -(k * (u_xx + u_zz) + grad_k_term) - forcing(x, z, case)
