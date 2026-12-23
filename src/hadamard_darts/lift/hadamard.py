"""Hadamard sphere-to-simplex lifting (project_proposal.tex, Section 3).

Reparametrizes each edge's architecture distribution p in the simplex
Delta^{K-1} by a point z on the unit sphere S^{K-1} via p = z ⊙ z, removing
the inequality constraints p_k >= 0 that make the simplex non-smooth.
"""

from __future__ import annotations

import torch

_EPS = 1e-12


def sphere_init(
    num_edges: int,
    num_ops: int,
    noise_std: float = 1e-3,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Initialize z^(e) near the uniform point 1/sqrt(K), then project to S^{K-1}."""
    base = torch.full((num_edges, num_ops), 1.0 / (num_ops**0.5))
    noise = torch.randn(num_edges, num_ops, generator=generator) * noise_std
    z = base + noise
    return z / z.norm(dim=-1, keepdim=True)


def lift(z: torch.Tensor) -> torch.Tensor:
    """p = z ⊙ z. Exactly on the simplex when z has unit L2 norm per row."""
    return z * z


def riemannian_grad(z: torch.Tensor, grad_p: torch.Tensor) -> torch.Tensor:
    """Riemannian gradient of g(z) = f(z⊙z) on S^{K-1}, from grad_p = ∇_p f.

    Euclidean gradient: ∇_z g = 2 * grad_p ⊙ z.
    Tangent projection removes the component along z (the sphere's normal).
    """
    euclidean_grad = 2.0 * grad_p * z
    radial = (euclidean_grad * z).sum(dim=-1, keepdim=True)
    return euclidean_grad - radial * z


def retract(z: torch.Tensor, tangent_grad: torch.Tensor, lr: float) -> torch.Tensor:
    """One Riemannian gradient-descent step followed by retraction (renormalization)."""
    step = z - lr * tangent_grad
    return step / step.norm(dim=-1, keepdim=True)


def discretize(z: torch.Tensor) -> torch.Tensor:
    """Per-edge arg max_k p_k = z_k^2, i.e. the operation kept after search."""
    return lift(z).argmax(dim=-1)


def entropy(p: torch.Tensor) -> torch.Tensor:
    """Mean entropy over edges, with the convention 0 log 0 = 0."""
    safe_log = torch.where(p > _EPS, p.log(), torch.zeros_like(p))
    per_edge = -(p * safe_log).sum(dim=-1)
    return per_edge.mean()
