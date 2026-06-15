"""Muon optimizer (MomentUm Orthogonalized by Newton-schulz).

Optimizes 2D hidden weight matrices by orthogonalizing the momentum update.
Embeddings, the LM head, and 1D parameters should use AdamW instead.

Reference: https://github.com/KellerJordan/Muon

Currently not implemented but a future improvement. PyTorch has a ``Muon``
class which is *likely* better for implementation anyway.
"""

import torch


@torch.no_grad()
def zeropower_via_newtonschulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Computes an appoximate orthogonalization of G via Newton-Schulz iteration.

    Returns a matrix with (approximately) the same singular vectors as G but with
    all singular values pushed toward 1. Runs in bf16 for speed.
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)  # quintic coefficients, tuned by K. Jordan
    X = G.bfloat16()
    transpose = G.size(0) > G.size(1)
    if transpose:
        X = X.T
    X = X / (X.norm() + 1e-7)  # scale so spectral norm <= 1
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transpose:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Muon: orthogonalized-momentum optimizer for 2D weight matrices."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add(p.grad)
                g = p.grad.add(buf, alpha=momentum) if group["nesterov"] else buf
                u = zeropower_via_newtonschulz(g, steps=group["ns_steps"])
                # shape-correction so the update RMS is consistent across matrices
                u *= max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(u.to(p.dtype), alpha=-lr)
