"""Calibration microbenchmarks with analytically known work, and the ledger fit.

Each kernel is a PyTorch CPU operation (the library the workloads use) repeated R times per call, so that a call
lasts milliseconds and its features are exactly R times those of one operation:

    gemm_N       C = A B, N x N                     f_mm = 2N^3,   bytes = 3N^2 x 4
    copy_X       dst.copy_(src), footprint X        bytes = 2n x 4 (read src, write dst)
    gelu_X       gelu(x) into a preallocated y      f_ew = n,      bytes = 2n x 4
    dispatch     add of two one-element tensors      n_kernels = 1  (the cost of issuing a kernel)

Footprints are chosen against the cache sizes of the host: L1 (32 KiB), L2 (1 MiB), LLC (16 MiB) and DRAM
(512 MiB) for copies. A kernel's bytes count as DRAM bytes when its footprint exceeds the last-level cache.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as fn

from . import _paths  # noqa: F401
from shared.reverse_cross import MODEL_FEATURES, fit_models

E = 4  # float32


@dataclass
class Kernel:
    name: str
    group: str              # gemm, copy, gelu, dispatch
    footprint: int          # bytes touched by one operation
    repeats: int
    features: dict[str, float]   # per call (repeats included)
    build: Callable[[], Callable[[], None]]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "group": self.group, "footprint_bytes": self.footprint, "repeats": self.repeats,
                "features_per_call": self.features}


def _features(f_mm: float, f_ew: float, nbytes: float, kernels: int, footprint: int, llc: int, r: int) -> dict[str, float]:
    dram = nbytes if footprint > llc else 0.0
    return {"f_mm": r * f_mm, "f_ew": r * f_ew, "flops": r * (f_mm + f_ew), "b_logical": r * nbytes, "bytes": r * nbytes,
            "b_dram": r * dram, "n_kernels": float(r * kernels)}


def _gemm(n: int, r: int, llc: int) -> Kernel:
    def build():
        g = torch.Generator().manual_seed(n)
        a, b, c = torch.randn(n, n, generator=g), torch.randn(n, n, generator=g), torch.empty(n, n)

        def run():
            for _ in range(r):
                torch.mm(a, b, out=c)
        return run
    fp = 3 * n * n * E
    return Kernel(f"gemm_{n}", "gemm", fp, r, _features(2.0 * n ** 3, 0, fp, 1, fp, llc, r), build)


def _copy(label: str, n: int, r: int, llc: int) -> Kernel:
    def build():
        src, dst = torch.ones(n), torch.empty(n)

        def run():
            for _ in range(r):
                dst.copy_(src)
        return run
    fp = 2 * n * E
    return Kernel(f"copy_{label}", "copy", fp, r, _features(0, 0, fp, 1, fp, llc, r), build)


def _gelu(label: str, n: int, r: int, llc: int) -> Kernel:
    def build():
        x, y = torch.randn(n, generator=torch.Generator().manual_seed(n)), torch.empty(n)

        def run():
            for _ in range(r):
                torch.ops.aten.gelu.out(x, out=y)
        return run
    fp = 2 * n * E
    return Kernel(f"gelu_{label}", "gelu", fp, r, _features(0, n, fp, 1, fp, llc, r), build)


def _dispatch(r: int, llc: int) -> Kernel:
    def build():
        a, b, c = torch.ones(1), torch.ones(1), torch.empty(1)

        def run():
            for _ in range(r):
                torch.add(a, b, out=c)
        return run
    return Kernel("dispatch", "dispatch", 3 * E, r, _features(0, 1, 3 * E, 1, 3 * E, llc, r), build)


def kernels(llc: int, scale: float = 1.0) -> list[Kernel]:
    """The calibration set. `scale` shrinks repeat counts for smoke runs."""
    def rep(x: int) -> int:
        return max(1, int(round(x * scale)))
    return [
        _gemm(512, rep(16), llc), _gemm(1024, rep(2), llc), _gemm(2048, 1, llc),
        _copy("l1_32k", 4 * 1024, rep(4000), llc), _copy("l2_1m", 128 * 1024, rep(400), llc),
        _copy("llc_16m", 2 * 1024 * 1024, rep(20), llc), _copy("dram_512m", 64 * 1024 * 1024, 1, llc),
        _gelu("llc_16m", 2 * 1024 * 1024, rep(10), llc), _gelu("dram_512m", 64 * 1024 * 1024, 1, llc),
        _dispatch(rep(5000), llc),
    ]


def model_rows(names: list[str], groups: list[str]) -> dict[str, np.ndarray]:
    """Which calibration rows each model is fitted on (the original plan: a from GEMMs, b from DRAM copies)."""
    names_a, groups_a = np.array(names), np.array(groups)
    gemm = groups_a == "gemm"
    dram_copy = names_a == "copy_dram_512m"
    every = np.ones(len(names), dtype=bool)
    return {"nominal": gemm | dram_copy, "flops_only": gemm, "bytes_only": dram_copy,
            "cache_aware": every, "cache_aware_no_dispatch": every, "cache_aware_no_dram": every}


def fit_ledger(rows: list[dict[str, Any]], n_boot: int, seed: int) -> dict:
    """rows: one per (block, kernel) with net joules per call and the kernel's per-call features."""
    names = [r["kernel"] for r in rows]
    groups = [r["group"] for r in rows]
    design = {k: np.array([r["features"][k] for r in rows], dtype=float)
              for k in ("f_mm", "f_ew", "flops", "b_logical", "bytes", "b_dram", "n_kernels")}
    energy = np.array([r["net_j_per_call"] for r in rows], dtype=float)
    blocks = np.array([r["block"] for r in rows])
    masks = model_rows(names, groups)
    models = {name: (MODEL_FEATURES[name], masks[name]) for name in MODEL_FEATURES}
    return fit_models(design, energy, blocks, models, n_boot=n_boot, seed=seed)
