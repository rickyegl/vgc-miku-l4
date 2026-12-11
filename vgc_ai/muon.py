"""Muon optimizer (Newton-Schulz orthogonalized momentum) paired with AdamW.

2D weight matrices (linear projections in attention, SwiGLU, and heads) use
Muon; embeddings, 1D norms/biases, and non-matrix parameters use AdamW.
Uses Moonlight aspect-ratio scaling (0.2 * sqrt(max(m, n))) so the same `lr`
and `weight_decay` as AdamW work directly without separate tuning.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the orthogonal polar factor of G via 5 cubic Newton-Schulz steps."""
    if G.ndim < 2:
        raise ValueError(f"Expected >= 2D tensor, got {G.ndim}D")
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.device.type == "cuda" else G.float()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


def split_muon_adamw_params(net: nn.Module):
    """Partition `net` parameters into (muon_2d_weights, adamw_other_params)."""
    emb_ids = {id(m.weight) for m in net.modules() if isinstance(m, nn.Embedding)}
    muon_params, adamw_params = [], []
    for p in net.parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and id(p) not in emb_ids:
            muon_params.append(p)
        else:
            adamw_params.append(p)
    return muon_params, adamw_params


class MuonWithAdamW:
    """Combined Muon (for 2D hidden matrices) + AdamW (for embeddings/1D params)."""

    def __init__(
        self,
        muon_params: list[torch.Tensor],
        adamw_params: list[torch.Tensor],
        lr: float = 3e-4,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-5,
        fused_adamw: bool = False,
    ):
        self.muon_params = list(muon_params)
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.muon_state: dict[int, torch.Tensor] = {}
        self.adamw = torch.optim.AdamW(
            adamw_params, lr=lr, weight_decay=weight_decay, eps=eps, fused=fused_adamw
        )

    @property
    def param_groups(self):
        return self.adamw.param_groups

    def zero_grad(self, set_to_none: bool = True):
        for p in self.muon_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.detach_()
                    p.grad.zero_()
        self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        for i, p in enumerate(self.muon_params):
            g = p.grad
            if g is None:
                continue
            buf = self.muon_state.get(i)
            if buf is None:
                buf = torch.zeros_like(g)
                self.muon_state[i] = buf
            buf.lerp_(g, 1.0 - self.momentum)
            update = g.lerp(buf, self.momentum) if self.nesterov else buf
            orth = zeropower_via_newtonschulz5(update, steps=self.ns_steps)
            scale = 0.2 * math.sqrt(max(p.shape[-2], p.shape[-1]))
            if self.weight_decay > 0.0:
                p.mul_(1.0 - self.lr * self.weight_decay)
            p.add_(orth.to(p.dtype), alpha=-self.lr * scale)
        self.adamw.step()

    def state_dict(self):
        return {
            "kind": "muon_adamw",
            "muon_state": {i: t.clone() for i, t in self.muon_state.items()},
            "adamw": self.adamw.state_dict(),
        }

    def load_state_dict(self, d: dict):
        if d.get("kind") != "muon_adamw":
            # Resuming from a legacy AdamW-only checkpoint: keep weights, start fresh optimizer state.
            self.muon_state = {}
            return
        self.muon_state = {
            int(i): t.to(device=self.muon_params[int(i)].device, dtype=self.muon_params[int(i)].dtype)
            for i, t in d["muon_state"].items()
            if int(i) < len(self.muon_params)
        }
        fused = [g.get("fused") for g in self.adamw.param_groups]
        self.adamw.load_state_dict(d["adamw"])
        for g, f in zip(self.adamw.param_groups, fused):
            g["fused"] = f
            if f:
                for q in g["params"]:
                    st = self.adamw.state.get(q, {})
                    if "step" in st:
                        st["step"] = st["step"].to(device=q.device, dtype=torch.float32)
