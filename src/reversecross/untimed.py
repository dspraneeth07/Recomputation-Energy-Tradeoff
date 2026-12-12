"""Untimed checks after the measured blocks: memory, learning quality, gradient equivalence, reconstruction error
and the profiler cross-check of the analytic FLOP counts. Nothing here produces energy."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from . import _paths  # noqa: F401
from ._paths import EXPERIMENT_ROOT, REPO_ROOT
from .cells import Cell
from .models import Batches, ReversibleNet, Trainer, gradients
from shared.memory_accounting import RevSpec

log = logging.getLogger("reversecross")


def os_peak(cell: Cell, threads: int) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(EXPERIMENT_ROOT / "src"), str(REPO_ROOT), env.get("PYTHONPATH", "")])
    cmd = [sys.executable, "-m", "reversecross.peak_worker", cell.family, str(cell.width), str(cell.batch),
           str(cell.depth), cell.policy, str(cell.segment or 0), str(threads)]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    if res.returncode != 0:
        return {"error": res.stderr[-500:]}
    return json.loads(res.stdout.strip().splitlines()[-1])


def profiler_counts(cell: Cell, cfg: dict[str, Any]) -> dict[str, Any]:
    from torch.profiler import ProfilerActivity, profile

    trainer = cell.trainer(cfg, seed=0)
    trainer.step()
    with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
        trainer.step()
    events = prof.events()
    top = [e for e in events if e.name.startswith("aten::") and (e.cpu_parent is None or not
                                                                  e.cpu_parent.name.startswith("aten::"))]
    return {"matmul_flops": float(sum(e.flops for e in events if e.flops and e.name in ("aten::mm", "aten::addmm"))),
            "top_level_aten_ops": len(top)}


def grad_equivalence(cells: list[Cell], cfg: dict[str, Any]) -> dict[str, Any]:
    out, ref = {}, {}
    for cell in cells:
        g = gradients(cell.trainer(cfg, seed=0))
        key = (cell.family, cell.shape)
        if cell.policy == "store":
            ref[key] = g
    for cell in cells:
        g = gradients(cell.trainer(cfg, seed=0))
        r = ref[(cell.family, cell.shape)]
        diff = max(float((a - b).abs().max()) for a, b in zip(g, r))
        scale = max(float(b.abs().max()) for b in r)
        out[cell.id] = {"max_abs_diff": diff, "max_abs_grad": scale, "relative": diff / scale if scale else 0.0}
    return out


def quality(cells: list[Cell], cfg: dict[str, Any]) -> dict[str, Any]:
    """Store trains for `steps`; every other policy trains `check_steps` and its parameters are compared with the
    store run's parameters at that step. Reconstruction also trains the full `steps` (its arithmetic differs)."""
    q = cfg["quality"]
    out: dict[str, Any] = {}
    by_shape: dict[tuple[str, str], list[Cell]] = {}
    for c in cells:
        by_shape.setdefault((c.family, c.shape), []).append(c)
    for (fam, shape), group in by_shape.items():
        store = next(c for c in group if c.policy == "store")
        t = store.trainer(cfg, seed=0)
        snapshot = None
        losses = []
        for i in range(q["steps"]):
            t.step()
            losses.append(t.last_loss)
            if i + 1 == q["check_steps"]:
                snapshot = [p.detach().clone() for p in t.model.parameters()]
        out[store.id] = {"final_train_loss": sum(losses[-q["tail"]:]) / q["tail"], "val_accuracy": accuracy(t)}
        for c in group:
            if c.policy == "store":
                continue
            steps = q["steps"] if c.policy == "reconstruct" else q["check_steps"]
            tc = c.trainer(cfg, seed=0)
            lc = []
            for i in range(steps):
                tc.step()
                lc.append(tc.last_loss)
                if i + 1 == q["check_steps"]:
                    pdiff = max(float((a.detach() - b).abs().max()) for a, b in zip(tc.model.parameters(), snapshot))
            rec = {"param_max_abs_diff_at_check": pdiff, "check_steps": q["check_steps"]}
            if c.policy == "reconstruct":
                rec.update({"final_train_loss": sum(lc[-q["tail"]:]) / q["tail"], "val_accuracy": accuracy(tc)})
            out[c.id] = rec
        log.info("quality %s %s done", fam, shape)
    return out


@torch.no_grad()
def accuracy(trainer: Trainer) -> float:
    right = total = 0
    for x, y in trainer.batches.val:
        model = trainer.model
        h = x
        for blk in model.blocks:
            h = blk(h)
        right += int((model.head(h).argmax(1) == y).sum())
        total += len(y)
    return right / total


def reconstruction_sweep(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    r = cfg["reconstruction"]
    rows = []
    for dtype_name in r["dtypes"]:
        dtype = getattr(torch, dtype_name)
        for depth in r["depths"]:
            for width in r["widths"]:
                for scale in r["scales"]:
                    for seed in r["seeds"]:
                        spec = RevSpec(width, r["batch"], depth)
                        net = ReversibleNet(spec, seed).to(dtype)
                        x = Batches(width, r["batch"], 10, seed, pool=1, dtype=dtype).items[0][0] * scale
                        with torch.no_grad():
                            y = net.trunk(x, "store")
                            xr = net.reconstruct_input(y)
                        err = (xr - x).abs()
                        rows.append({"dtype": dtype_name, "depth": depth, "width": width, "scale": scale, "seed": seed,
                                     "max_abs": float(err.max()), "rel_l2": float(err.norm() / x.norm()),
                                     "exact_elements": float((xr == x).float().mean())})
    return rows


def run_untimed(cfg: dict[str, Any], out: Path, cells: list[Cell]) -> dict[str, Any]:
    from .cells import cell_costs  # noqa: F401

    res: dict[str, Any] = {}
    threads = cfg["threads"]
    res["os_peak"] = {c.id: os_peak(c, threads) for c in cells}
    log.info("memory done")
    res["profiler"] = {c.id: profiler_counts(c, cfg) for c in cells}
    log.info("profiler done")
    res["gradients"] = grad_equivalence(cells, cfg)
    log.info("gradients done")
    res["reconstruction"] = reconstruction_sweep(cfg)
    log.info("reconstruction done")
    res["quality"] = quality(cells, cfg)
    (Path(out) / "untimed.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return {"file": "untimed.json"}
