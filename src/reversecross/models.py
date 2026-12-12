"""The two model families and every storage, recomputation and reconstruction policy, on the CPU only.

Residual MLP (`MLPSpec`), L blocks of y = x + W2 gelu(W1 x + b1) + b2 and a linear head:
    store      autograd keeps x, u = W1 x + b1 and z = gelu(u) of every block
    selective  z is not kept; it is recomputed from u inside the backward of W2 (Korthikanti et al. 2022 style)
    block      every block is checkpointed (torch.utils.checkpoint, non-reentrant): only its input is kept
    segment    segments of k blocks are checkpointed: only segment inputs are kept
    quadratic  nothing but the network input is kept; block i is recomputed from the input in the backward pass

Reversible network (`RevSpec`), L additive coupling blocks y1 = x1 + F(x2), y2 = x2 + G(y1):
    store        autograd keeps the inputs and hidden activations of every F and G
    block        every coupling block is checkpointed
    reconstruct  only the network output is kept; inputs are rebuilt as x2 = y2 - G(y1), x1 = y1 - F(x2)
                 (Gomez et al. 2017, Algorithm 1)

All policies of one family compute the same mathematical gradient. `store`, `selective`, `block` and `segment`
also compute the same floating-point operations on the same inputs, so their gradients agree to rounding;
`reconstruct` uses rebuilt inputs, so its gradients differ by the reconstruction error, which is measured.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as fn
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import _paths  # noqa: F401
from shared.memory_accounting import MLP_POLICIES, REV_POLICIES, MLPSpec, RevSpec

DEVICE = torch.device("cpu")


def _gelu_grad(grad: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return torch.ops.aten.gelu_backward(grad, u)


class GeluLinear(torch.autograd.Function):
    """v = gelu(u) W^T + b, keeping u but not gelu(u); gelu(u) is recomputed in backward."""

    @staticmethod
    def forward(ctx, u, weight, bias):
        z = fn.gelu(u)
        ctx.save_for_backward(u, weight)
        return torch.addmm(bias, z, weight.t())

    @staticmethod
    def backward(ctx, gv):
        u, weight = ctx.saved_tensors
        z = fn.gelu(u)                     # the recomputation
        grad_w = gv.t().mm(z)
        grad_b = gv.sum(0)
        gz = gv.mm(weight)
        return _gelu_grad(gz, u), grad_w, grad_b


class MLPBlock(nn.Module):
    def __init__(self, width: int, hidden: int, depth: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)
        with torch.no_grad():  # keep the residual stream stable at every depth
            self.fc2.weight.mul_(1.0 / math.sqrt(2.0 * depth))
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(fn.gelu(self.fc1(x)))

    def forward_selective(self, x: torch.Tensor) -> torch.Tensor:
        return x + GeluLinear.apply(self.fc1(x), self.fc2.weight, self.fc2.bias)


class ResidualMLP(nn.Module):
    def __init__(self, spec: MLPSpec, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.spec = spec
        self.blocks = nn.ModuleList(MLPBlock(spec.width, spec.hidden, spec.depth) for _ in range(spec.depth))
        self.head = nn.Linear(spec.width, spec.classes)

    def trunk(self, x: torch.Tensor, policy: str, segment: int | None = None) -> torch.Tensor:
        if policy == "store":
            for blk in self.blocks:
                x = blk(x)
        elif policy == "selective":
            for blk in self.blocks:
                x = blk.forward_selective(x)
        elif policy == "block":
            for blk in self.blocks:
                x = checkpoint(blk, x, use_reentrant=False)
        elif policy == "segment":
            k = segment or max(1, math.ceil(math.sqrt(len(self.blocks))))
            for start in range(0, len(self.blocks), k):
                part = self.blocks[start:start + k]
                x = checkpoint(lambda t, p=part: _run(p, t), x, use_reentrant=False)
        else:
            raise ValueError(f"policy {policy} has no single forward; use quadratic_step")
        return x


def _run(blocks, x: torch.Tensor) -> torch.Tensor:
    for blk in blocks:
        x = blk(x)
    return x


def quadratic_backward(model: ResidualMLP, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Aggressive recomputation: keep only the input. Forward without grad for the loss; then, for block i from the
    last to the first, recompute its input from x through blocks 0..i-1 without grad and backpropagate block i."""
    blocks = model.blocks
    with torch.no_grad():
        h = _run(blocks, x)
    h = h.detach().requires_grad_(True)
    loss = fn.cross_entropy(model.head(h), target)
    loss.backward()
    grad = h.grad
    for i in range(len(blocks) - 1, -1, -1):
        with torch.no_grad():
            hi = _run(blocks[:i], x)
        hi = hi.detach().requires_grad_(i > 0)
        out = blocks[i](hi)
        out.backward(grad)
        grad = hi.grad if i > 0 else None
    return loss.detach()


# Reversible family
class SubNet(nn.Module):
    def __init__(self, channels: int, hidden: int, depth: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        with torch.no_grad():
            self.fc2.weight.mul_(1.0 / math.sqrt(2.0 * depth))
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(fn.gelu(self.fc1(x)))


class Coupling(nn.Module):
    def __init__(self, channels: int, hidden: int, depth: int) -> None:
        super().__init__()
        self.f = SubNet(channels, hidden, depth)
        self.g = SubNet(channels, hidden, depth)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        y1 = x1 + self.f(x2)
        y2 = x2 + self.g(y1)
        return torch.cat([y1, y2], dim=1)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y1, y2 = y.chunk(2, dim=1)
        x2 = y2 - self.g(y1)
        x1 = y1 - self.f(x2)
        return torch.cat([x1, x2], dim=1)


class _RevStack(torch.autograd.Function):
    """Runs the coupling blocks without keeping activations and rebuilds them in backward."""

    @staticmethod
    def forward(ctx, x, blocks, *params):
        ctx.blocks = blocks
        with torch.no_grad():
            for blk in blocks:
                x = blk(x)
        ctx.save_for_backward(x.detach())
        return x

    @staticmethod
    def backward(ctx, grad_y):
        blocks = ctx.blocks
        (y,) = ctx.saved_tensors
        y = y.detach()
        for blk in reversed(blocks):
            y1, y2 = y.detach().chunk(2, dim=1)
            dy1, dy2 = grad_y.chunk(2, dim=1)
            with torch.enable_grad():
                z1 = y1.detach().requires_grad_(True)
                g_out = blk.g(z1)
                x2 = (y2 - g_out).detach().requires_grad_(True)
                f_out = blk.f(x2)
            x1 = (y1 - f_out).detach()
            gp = list(blk.g.parameters())
            gz1, *g_grads = torch.autograd.grad(g_out, [z1] + gp, dy2)
            dy1_total = dy1 + gz1
            fp = list(blk.f.parameters())
            gx2, *f_grads = torch.autograd.grad(f_out, [x2] + fp, dy1_total)
            for p, g in zip(gp + fp, g_grads + f_grads):
                p.grad = g if p.grad is None else p.grad + g
            grad_y = torch.cat([dy1_total, dy2 + gx2], dim=1)
            y = torch.cat([x1, x2.detach()], dim=1)
        ctx.blocks = None
        return (grad_y, None) + tuple(None for _ in ctx.needs_input_grad[2:])


class ReversibleNet(nn.Module):
    def __init__(self, spec: RevSpec, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.spec = spec
        self.blocks = nn.ModuleList(Coupling(spec.half, spec.hidden, spec.depth) for _ in range(spec.depth))
        self.head = nn.Linear(spec.width, spec.classes)

    def trunk(self, x: torch.Tensor, policy: str) -> torch.Tensor:
        if policy == "store":
            return _run(self.blocks, x)
        if policy == "block":
            for blk in self.blocks:
                x = checkpoint(blk, x, use_reentrant=False)
            return x
        if policy == "reconstruct":
            # parameters are passed so autograd calls backward; their grads are written inside backward
            return _RevStack.apply(x, self.blocks, *[p for blk in self.blocks for p in blk.parameters()])
        raise ValueError(f"unknown reversible policy {policy}")

    def reconstruct_input(self, y: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            for blk in reversed(self.blocks):
                y = blk.inverse(y)
        return y


# Training
class Batches:
    """A fixed pool of Gaussian-mixture batches, identical for every policy with the same seed."""

    def __init__(self, width: int, batch: int, classes: int, seed: int, pool: int = 8, separation: float = 0.35,
                 dtype: torch.dtype = torch.float32, validation: int = 2) -> None:
        g = torch.Generator().manual_seed(10_000 + seed)
        means = torch.randn(classes, width, generator=g) * separation

        def draw():
            y = torch.randint(0, classes, (batch,), generator=g)
            return (means[y] + torch.randn(batch, width, generator=g)).to(dtype), y
        self.items = [draw() for _ in range(pool)]
        self.val = [draw() for _ in range(validation)]   # held out: never used for training
        self.i = 0

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.items[self.i % len(self.items)]
        self.i += 1
        return item


def make_model(family: str, spec, seed: int) -> nn.Module:
    return ResidualMLP(spec, seed) if family == "mlp" else ReversibleNet(spec, seed)


def loss_and_backward(model: nn.Module, policy: str, x: torch.Tensor, y: torch.Tensor,
                      segment: int | None = None) -> torch.Tensor:
    if isinstance(model, ResidualMLP) and policy == "quadratic":
        return quadratic_backward(model, x, y)
    h = model.trunk(x, policy, segment) if isinstance(model, ResidualMLP) else model.trunk(x, policy)
    loss = fn.cross_entropy(model.head(h), y)
    loss.backward()
    return loss.detach()


class Trainer:
    """One training step per call: zero grads, forward, backward under the policy, SGD with momentum."""

    def __init__(self, family: str, spec, policy: str, seed: int, lr: float = 0.02, momentum: float = 0.9,
                 segment: int | None = None, dtype: torch.dtype = torch.float32) -> None:
        if policy not in (MLP_POLICIES if family == "mlp" else REV_POLICIES):
            raise ValueError(f"policy {policy} is not defined for family {family}")
        self.family, self.spec, self.policy, self.segment = family, spec, policy, segment
        self.model = make_model(family, spec, seed).to(DEVICE, dtype)
        self.batches = Batches(spec.width, spec.batch, spec.classes, seed, dtype=dtype)
        self.opt = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum, foreach=False)
        self.last_loss = float("nan")

    def step(self) -> None:
        x, y = self.batches.next()
        self.opt.zero_grad(set_to_none=False)
        loss = loss_and_backward(self.model, self.policy, x, y, self.segment)
        self.opt.step()
        self.last_loss = float(loss)

    def callable(self) -> Callable[[], None]:
        return self.step


def gradients(trainer: Trainer) -> list[torch.Tensor]:
    """Gradients of one step from the current parameters (no optimizer update)."""
    x, y = trainer.batches.items[0]
    trainer.model.zero_grad(set_to_none=True)
    loss_and_backward(trainer.model, trainer.policy, x, y, trainer.segment)
    return [p.grad.detach().clone() for p in trainer.model.parameters()]
