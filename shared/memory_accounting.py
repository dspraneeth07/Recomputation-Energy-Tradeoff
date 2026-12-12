"""Analytic operation and memory-traffic accounting for storing, recomputing and reconstructing activations.

Every quantity here is a *theoretical* count derived from tensor shapes (evidence level 1). Profiler-derived and
operating-system measurements are separate evidence levels and live with the experiments that collect them:

    EVIDENCE_LEVELS[0]  theoretical tensor bytes             shapes x element size, from this module
    EVIDENCE_LEVELS[1]  estimated logical memory operations  every kernel's reads and writes, from this module
    EVIDENCE_LEVELS[2]  profiler-derived traffic             allocator events recorded by torch.profiler
    EVIDENCE_LEVELS[3]  hardware-counter traffic             cache and DRAM counters (not readable on every host)

Counting conventions (stated, not physical):
- a matrix product of (m x k) by (k x n) is 2mkn FLOPs (multiply and add);
- an elementwise kernel is one FLOP per output element, whatever function it applies (so GELU and an addition
  count the same); this is the usual convention of FLOP counters, and the cache-aware model in
  `shared.reverse_cross` gives elementwise work its own coefficient for that reason;
- a kernel moves the bytes of every tensor it reads and every tensor it writes, once (logical traffic, no
  write-allocate and no cache reuse);
- estimated DRAM traffic of a saved activation is one write after the forward pass and one read in the backward pass,
  counted only when the saved footprint of a step exceeds the last-level cache. This is a declared estimate.

The families described:
- `MLPSpec`: L residual blocks y = x + W2 gelu(W1 x + b1) + b2, width d, hidden h, batch B, a linear head;
- `RevSpec`: L additive coupling blocks y1 = x1 + F(x2), y2 = x2 + G(y1), with F and G of the same MLP form on
  half the width.

Policies for `MLPSpec`: store, selective (recompute the GELU output), block (checkpoint every block),
segment (checkpoint segments of k blocks), quadratic (store nothing; recompute block i from the network input).
Policies for `RevSpec`: store, block (checkpoint every block), reconstruct (invert the coupling).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

EVIDENCE_LEVELS = ("theoretical_tensor_bytes", "estimated_logical_memory_operations", "profiler_derived_traffic",
                   "hardware_counter_traffic")
MLP_POLICIES = ("store", "selective", "block", "segment", "quadratic")
REV_POLICIES = ("store", "block", "reconstruct")
FEATURES = ("f_mm", "f_ew", "b_logical", "b_dram", "n_kernels")


@dataclass(frozen=True)
class MLPSpec:
    width: int
    batch: int
    depth: int
    hidden_ratio: int = 4
    classes: int = 10
    element_bytes: int = 4

    @property
    def hidden(self) -> int:
        return self.hidden_ratio * self.width

    def parameters(self) -> int:
        d, h = self.width, self.hidden
        return self.depth * (2 * d * h + h + d) + d * self.classes + self.classes


@dataclass(frozen=True)
class RevSpec:
    width: int
    batch: int
    depth: int
    hidden_ratio: int = 4
    classes: int = 10
    element_bytes: int = 4

    @property
    def half(self) -> int:
        return self.width // 2

    @property
    def hidden(self) -> int:
        return self.hidden_ratio * self.half

    def parameters(self) -> int:
        c, h = self.half, self.hidden
        return self.depth * 2 * (2 * c * h + h + c) + self.width * self.classes + self.classes


@dataclass
class Costs:
    """Per-training-step counts. Bytes are logical; `b_dram` is the declared DRAM estimate."""
    f_mm: float = 0.0
    f_ew: float = 0.0
    b_logical: float = 0.0
    b_dram: float = 0.0
    n_kernels: float = 0.0
    saved_activation_bytes: float = 0.0
    dropped_activation_bytes: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def flops(self) -> float:
        return self.f_mm + self.f_ew

    def add(self, other: "Costs", times: float = 1.0) -> None:
        for name in FEATURES:
            setattr(self, name, getattr(self, name) + times * getattr(other, name))

    def vector(self) -> list[float]:
        return [getattr(self, name) for name in FEATURES]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["flops"] = self.flops
        return out


def _mm(m: int, k: int, n: int, e: int) -> Costs:
    return Costs(f_mm=2.0 * m * k * n, b_logical=float(e * (m * k + k * n + m * n)), n_kernels=1)


def _ew(n: int, reads: int, e: int) -> Costs:
    return Costs(f_ew=float(n), b_logical=float(e * n * (reads + 1)), n_kernels=1)


def _mlp_forward(B: int, d: int, h: int, e: int) -> Costs:
    """One block forward: addmm, gelu, addmm, residual add (bias adds are fused into addmm)."""
    c = Costs()
    c.add(_mm(B, d, h, e))
    c.add(_ew(B * h, 1, e))
    c.add(_mm(B, h, d, e))
    c.add(_ew(B * d, 2, e))
    return c


def _mlp_backward(B: int, d: int, h: int, e: int) -> Costs:
    """One block backward given the output gradient: weight and input gradients of both linears, two bias
    reductions, gelu_backward and the residual sum."""
    c = Costs()
    c.add(_mm(h, B, d, e))       # grad W2 = gv^T z
    c.add(_ew(B * d, 1, e))      # grad b2
    c.add(_mm(B, d, h, e))       # grad z = gv W2
    c.add(_ew(B * h, 2, e))      # gelu_backward(gz, u)
    c.add(_mm(d, B, h, e))       # grad W1 = gu^T x
    c.add(_ew(B * h, 1, e))      # grad b1
    c.add(_mm(B, h, d, e))       # grad x part = gu W1
    c.add(_ew(B * d, 2, e))      # residual: gx = gy + gx part
    return c


def _head(B: int, d: int, classes: int, e: int) -> Costs:
    c = Costs()
    c.add(_mm(B, d, classes, e))          # logits
    c.add(_ew(B * classes, 1, e), 4)      # log-softmax, loss and their gradients (small)
    c.add(_mm(classes, B, d, e))          # grad of head weight
    c.add(_mm(B, classes, d, e))          # grad into the network
    return c


def _optimizer(params: int, e: int) -> Costs:
    """SGD with momentum: v = mu v + g; p -= lr v. Two elementwise kernels per parameter tensor, counted in bulk."""
    c = Costs()
    c.add(_ew(params, 2, e))
    c.add(_ew(params, 2, e))
    c.add(_ew(params, 0, e))  # zero the gradients
    return c


def _dram(c: Costs, footprint: float, llc_bytes: float, saved: float) -> None:
    if footprint > llc_bytes:
        c.b_dram += 2.0 * saved
        c.notes.append("saved activations exceed the last-level cache: counted as DRAM write and read")


def mlp_costs(spec: MLPSpec, policy: str, llc_bytes: float, segment: int | None = None) -> Costs:
    """Per-step counts of one training step of the residual MLP under a storage or recomputation policy."""
    if policy not in MLP_POLICIES:
        raise ValueError(f"unknown MLP policy {policy}")
    B, d, h, L, e = spec.batch, spec.width, spec.hidden, spec.depth, spec.element_bytes
    fwd, bwd = _mlp_forward(B, d, h, e), _mlp_backward(B, d, h, e)
    x_b, u_b, z_b = e * B * d, e * B * h, e * B * h
    store_saved = L * (x_b + u_b + z_b)
    c = Costs()
    c.add(fwd, L)
    c.add(bwd, L)
    c.add(_head(B, d, spec.classes, e))
    c.add(_optimizer(spec.parameters(), e))
    # the network input needs no gradient: autograd skips the first block's input-gradient product and sum
    c.add(_mm(B, h, d, e), -1)
    c.add(_ew(B * d, 2, e), -1)
    if policy == "store":
        saved = store_saved
    elif policy == "selective":
        c.add(_ew(B * h, 1, e), L)                    # recompute z = gelu(u) before grad W2
        saved = L * (x_b + u_b)
    elif policy == "block":
        c.add(fwd, L)                                 # each block's forward runs again in backward
        saved = L * x_b
    elif policy == "segment":
        k = segment or max(1, math.ceil(math.sqrt(L)))
        c.add(fwd, L)
        saved = math.ceil(L / k) * x_b
        c.notes.append(f"segments of {k} blocks")
    else:  # quadratic
        c.add(fwd, L * (L + 1) / 2)                   # block i: i blocks without grad, then block i with grad
        saved = x_b
    c.saved_activation_bytes = float(saved)
    c.dropped_activation_bytes = float(store_saved - saved)
    _dram(c, store_saved, llc_bytes, saved)
    return c


def _rev_sub(B: int, c: int, h: int, e: int) -> tuple[Costs, Costs]:
    """F or G: addmm (c->h), gelu, addmm (h->c); forward and backward, and the coupling add."""
    f = Costs()
    f.add(_mm(B, c, h, e))
    f.add(_ew(B * h, 1, e))
    f.add(_mm(B, h, c, e))
    f.add(_ew(B * c, 2, e))  # coupling add
    b = Costs()
    b.add(_mm(h, B, c, e))
    b.add(_ew(B * c, 1, e))
    b.add(_mm(B, c, h, e))
    b.add(_ew(B * h, 2, e))
    b.add(_mm(c, B, h, e))
    b.add(_ew(B * h, 1, e))
    b.add(_mm(B, h, c, e))
    b.add(_ew(B * c, 2, e))  # gradient accumulation through the coupling
    return f, b


def rev_costs(spec: RevSpec, policy: str, llc_bytes: float) -> Costs:
    """Per-step counts of the reversible coupling network under store, per-block checkpoint or reconstruction."""
    if policy not in REV_POLICIES:
        raise ValueError(f"unknown reversible policy {policy}")
    B, ch, h, L, e = spec.batch, spec.half, spec.hidden, spec.depth, spec.element_bytes
    f, b = _rev_sub(B, ch, h, e)
    block_fwd, block_bwd = Costs(), Costs()
    block_fwd.add(f, 2)
    block_bwd.add(b, 2)
    per_block_saved = 2 * (e * B * ch + 2 * e * B * h)   # F and G each keep their input, u and z
    store_saved = L * per_block_saved
    c = Costs()
    c.add(block_fwd, L)
    c.add(block_bwd, L)
    c.add(_head(B, spec.width, spec.classes, e))
    c.add(_optimizer(spec.parameters(), e))
    if policy != "reconstruct":
        # autograd skips the input gradient of the first F; the reconstruction computes it (autograd.grad on x2)
        c.add(_mm(B, h, ch, e), -1)
    if policy == "store":
        saved = store_saved
    elif policy == "block":
        c.add(block_fwd, L)
        saved = L * e * B * spec.width
    else:  # reconstruct (Gomez et al., Alg. 1): G(y1) and F(x2) are evaluated once, with grad, and also invert
        c.add(block_fwd, L)                                   # F and G evaluated again in backward
        c.add(_ew(B * ch, 2, e), 2 * L)                       # x2 = y2 - G(y1), x1 = y1 - F(x2)
        saved = e * B * spec.width                            # only the network output is kept
    c.saved_activation_bytes = float(saved)
    c.dropped_activation_bytes = float(store_saved - saved)
    _dram(c, store_saved, llc_bytes, saved)
    return c


def delta(recompute: Costs, store: Costs) -> dict[str, float]:
    """recompute minus store for every feature, plus the storage traffic avoided (2 x dropped bytes)."""
    out = {name: getattr(recompute, name) - getattr(store, name) for name in FEATURES}
    out["flops"] = recompute.flops - store.flops
    out["saved_traffic_bytes"] = 2.0 * recompute.dropped_activation_bytes
    out["dropped_activation_bytes"] = recompute.dropped_activation_bytes
    return out


def crossover_ratio(d: dict[str, float]) -> float:
    """Storage traffic avoided per extra FLOP (bytes/FLOP); infinite when no FLOP is added."""
    return math.inf if d["flops"] <= 0 else d["saved_traffic_bytes"] / d["flops"]
