"""The measured cells and the preregistered comparisons built from config.yaml.

A cell is one (family, shape, policy). A configuration is one (shape, recomputation policy) compared with the
store policy of the same shape; the 24 MLP configurations are the confirmatory panel of H3.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import _paths  # noqa: F401
from shared.memory_accounting import MLPSpec, RevSpec, delta, mlp_costs, rev_costs, Costs


@dataclass(frozen=True)
class Cell:
    id: str
    family: str          # mlp or rev
    shape: str
    policy: str
    width: int
    batch: int
    depth: int
    segment: int | None = None

    def spec(self, cfg: dict[str, Any]):
        m = cfg["model"]
        cls = MLPSpec if self.family == "mlp" else RevSpec
        return cls(self.width, self.batch, self.depth, m["hidden_ratio"], m["classes"])

    def trainer(self, cfg: dict[str, Any], seed: int):
        from .models import Trainer

        m = cfg["model"]
        return Trainer(self.family, self.spec(cfg), self.policy, seed, m["lr"], m["momentum"], self.segment)


def mlp_cells(cfg: dict[str, Any]) -> list[Cell]:
    out = []
    for s in cfg["mlp_shapes"]:
        for p in ["store"] + list(cfg["recompute_policies"]):
            seg = s.get("segment") if p == "segment" else None
            out.append(Cell(f"{s['id']}-{p}", "mlp", s["id"], p, s["width"], s["batch"], s["depth"], seg))
    return out


def rev_cells(cfg: dict[str, Any]) -> list[Cell]:
    return [Cell(f"{s['id']}-{p}", "rev", s["id"], p, s["width"], s["batch"], s["depth"])
            for s in cfg["reversible_shapes"] for p in ("store", "block", "reconstruct")]


def comparisons(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """C01..C24: every MLP shape x recomputation policy against store (confirmatory); then the reversible
    comparisons (block and reconstruct against store), which are reported but are not part of H3."""
    out, n = [], 0
    for s in cfg["mlp_shapes"]:
        for p in cfg["recompute_policies"]:
            n += 1
            out.append({"id": f"C{n:02d}", "role": "confirmatory", "family": "mlp", "shape": s["id"], "policy": p,
                        "cell": f"{s['id']}-{p}", "baseline": f"{s['id']}-store"})
    for s in cfg["reversible_shapes"]:
        for p in ("block", "reconstruct"):
            out.append({"id": f"{s['id']}-{p}-vs-store", "role": "reversible", "family": "rev", "shape": s["id"],
                        "policy": p, "cell": f"{s['id']}-{p}", "baseline": f"{s['id']}-store"})
    return out


def cell_costs(cell: Cell, llc: int, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    if cell.family == "mlp":
        c = mlp_costs(MLPSpec(cell.width, cell.batch, cell.depth), cell.policy, llc, cell.segment)
    else:
        c = rev_costs(RevSpec(cell.width, cell.batch, cell.depth), cell.policy, llc)
    return c.to_dict()


def comparison_delta(costs: dict[str, dict[str, Any]], comp: dict[str, Any]) -> dict[str, float]:
    def as_costs(d):
        c = Costs(**{k: d[k] for k in ("f_mm", "f_ew", "b_logical", "b_dram", "n_kernels", "saved_activation_bytes",
                                       "dropped_activation_bytes")})
        return c
    return delta(as_costs(costs[comp["cell"]]), as_costs(costs[comp["baseline"]]))
