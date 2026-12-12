"""The measured session, in the order the preregistration fixes:

    0. untimed: hardware characterization and the analytic costs of every cell;
    1. calibration blocks: idle, reference kernel and the calibration microbenchmarks in shuffled order;
    2. the ledger is fitted and every prediction is written and hashed (predictions.json) - before any
       confirmatory window is measured;
    3. confirmatory blocks: idle, reference kernel and every training cell in shuffled order, block b with seed b;
    4. untimed: memory (allocator peak and operating-system peak), learning quality, gradient equivalence and
       reconstruction error.

Raw windows are written as they happen, so an interrupted session keeps its data.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import logging
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from . import _paths  # noqa: F401
from .backends import open_backend
from .calibration import fit_ledger, kernels
from .cells import Cell, comparisons, mlp_cells, rev_cells, cell_costs
from .hardware import characterize
from .predictions import predict_all
from .provenance import environment, git_state, now_utc, preregistration_hash, sha256_file

log = logging.getLogger("reversecross")
WINDOW_FIELDS = ["phase", "block", "seed", "order", "item", "group", "window", "wall_s", "cpu_s", "calls", "steps",
                 "foreign_cores", "energy_total_j", "label", "source_tag", "started_utc"]


class Session:
    def __init__(self, cfg: dict[str, Any], out: Path, backend=None) -> None:
        self.cfg = cfg
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if backend is not None:
            self.backend, self.backend_info = backend, backend.describe()
        else:
            self.backend, self.backend_info = open_backend(cfg["measurement"]["validation"],
                                                           require_measured=bool(cfg["energy"].get("requires_measured")))
        self._csv = (self.out / "windows.csv").open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._csv, fieldnames=WINDOW_FIELDS)
        self._writer.writeheader()

    def window(self, fn, seconds: float, steps_per_call: int, **keys: Any) -> dict[str, Any]:
        started = now_utc()
        w = self.backend.measure(fn, seconds)
        row = {**{k: "" for k in WINDOW_FIELDS}, **keys, "wall_s": w.wall_s, "cpu_s": w.cpu_s, "calls": w.calls,
               "steps": w.calls * steps_per_call, "foreign_cores": w.foreign_cores,
               "energy_total_j": "" if w.energy_j is None else w.energy_j, "label": w.label, "source_tag": w.source_tag,
               "started_utc": started}
        self._writer.writerow(row)
        self._csv.flush()
        return row

    def idle(self, block: int, phase: str) -> None:
        self.window(lambda: time.sleep(0.05), self.cfg["measurement"]["idle_seconds"], 0, phase=phase, block=block,
                    item="idle", group="idle")

    def reference(self, kernel, block: int, phase: str) -> None:
        m = self.cfg["measurement"]
        for k in range(m["reference_windows"]):
            self.window(kernel, m["reference_seconds"], 0, phase=phase, block=block, item="reference",
                        group="reference", window=k)

    def close(self) -> None:
        self._csv.close()


def _calibration_blocks(session: Session, cfg: dict[str, Any], ref, rng: np.random.Generator, llc: int) -> list:
    m, c = cfg["measurement"], cfg["calibration"]
    ks = kernels(llc, c.get("scale", 1.0))
    for b in range(c["blocks"]):
        session.idle(b, "calibration")
        session.reference(ref, b, "calibration")
        for position, i in enumerate(rng.permutation(len(ks))):
            k = ks[i]
            run = k.build()
            run()  # unmeasured: allocation and first touch
            for w in range(m["windows_per_cell"]):
                session.window(run, m["calibration_seconds"], 1, phase="calibration", block=b, order=position,
                               item=k.name, group=k.group, window=w)
        log.info("calibration block %d done", b)
    session.idle(c["blocks"], "calibration")
    return ks


def _confirmatory_blocks(session: Session, cfg: dict[str, Any], cells: list[Cell], ref, rng: np.random.Generator) -> None:
    m = cfg["measurement"]
    for b in range(cfg["blocks"]):
        session.idle(b, "confirmatory")
        session.reference(ref, b, "confirmatory")
        for position, i in enumerate(rng.permutation(len(cells))):
            cell = cells[i]
            trainer = cell.trainer(cfg, seed=b)
            trainer.step()  # unmeasured: allocation, first touch and lazy initialisation
            for w in range(m["windows_per_cell"]):
                session.window(trainer.step, m["window_seconds"], 1, phase="confirmatory", block=b, seed=b,
                               order=position, item=cell.id, group=cell.family, window=w)
            del trainer
        log.info("confirmatory block %d done", b)
    session.idle(cfg["blocks"], "confirmatory")


def calibration_rows(windows: list[dict[str, Any]], ks: list) -> list[dict[str, Any]]:
    """Net joules per call for every (block, kernel): window energy minus the block's idle power x duration."""
    by_kernel = {k.name: k for k in ks}
    idle = {}
    for r in windows:
        if r["phase"] == "calibration" and r["item"] == "idle" and r["energy_total_j"] != "":
            idle[int(r["block"])] = float(r["energy_total_j"]) / float(r["wall_s"])
    acc: dict[tuple[int, str], list[tuple[float, float]]] = {}
    for r in windows:
        if r["phase"] != "calibration" or r["item"] not in by_kernel or r["energy_total_j"] == "":
            continue
        b = int(r["block"])
        net = (float(r["energy_total_j"]) - idle[b] * float(r["wall_s"])) / int(r["calls"])
        acc.setdefault((b, r["item"]), []).append((net, float(r["wall_s"]) / int(r["calls"])))
    return [{"block": b, "kernel": name, "group": by_kernel[name].group, "features": by_kernel[name].features,
             "net_j_per_call": float(np.mean([v[0] for v in vals])), "s_per_call": float(np.mean([v[1] for v in vals])),
             "idle_w": idle[b], "windows": len(vals)} for (b, name), vals in sorted(acc.items())]


def _read_windows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run_session(cfg: dict[str, Any], out: Path, backend=None) -> dict[str, Any]:
    from shared.energy_ledger import _SOURCE  # noqa: F401
    from shared.reverse_cross import Ledger
    from jouleledger import hardware as jl_hw
    from jouleledger.workloads import reference_kernel
    from threadpoolctl import threadpool_limits

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    threads = cfg["threads"]
    pinned = jl_hw.apply_cpu_placement(threads, cfg.get("pin_to_performance_cores", False))
    priority = jl_hw.raise_priority(cfg.get("process_priority"))
    manifest: dict[str, Any] = {"started_utc": now_utc(), "config": cfg, "preregistration_sha256": preregistration_hash(),
                                "git": git_state(), "environment": environment(), "threads": threads,
                                "pinned_cpus": pinned, "priority": priority}
    hw = characterize(threads, cfg["llc_fallback_bytes"], measure_throughput=cfg["mode"] != "smoke")
    manifest["hardware"] = hw
    llc = int(hw["llc_bytes"])
    cells = mlp_cells(cfg) + rev_cells(cfg)
    costs = {c.id: cell_costs(c, llc) for c in cells}
    (out / "costs.json").write_text(json.dumps(costs, indent=1), encoding="utf-8")
    rng = np.random.default_rng(cfg["statistics"]["seed"])
    with threadpool_limits(threads), (jl_hw.prevent_sleep() if cfg["mode"] != "smoke" else nullcontext(False)):
        import torch

        torch.set_num_threads(threads)
        session = Session(cfg, out, backend)
        manifest["backend"] = session.backend_info
        ref = reference_kernel(512 if cfg["mode"] == "smoke" else 1024)
        warm = cells[0].trainer(cfg, seed=99)
        deadline = time.perf_counter() + cfg["measurement"]["warmup_seconds"]
        while time.perf_counter() < deadline:
            warm.step()
        del warm
        # 1. calibration
        ks = _calibration_blocks(session, cfg, ref, rng, llc)
        session._csv.flush()
        rows = calibration_rows(_read_windows(out / "windows.csv"), ks)
        (out / "calibration_rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        manifest["calibration_finished_utc"] = now_utc()
        # 2. ledger and frozen predictions
        measured = session.backend_info.get("label") == "DIRECT_CPU_ENERGY"
        if measured:
            models = fit_ledger(rows, cfg["calibration"]["bootstrap"], cfg["statistics"]["seed"])
            device = {"cpu_model": hw.get("cpu_model"), "threads": threads, "llc_bytes": llc, "pinned_cpus": pinned,
                      "torch": hw["torch"]["version"], "blas": hw["torch"]["blas"]}
            ledger = Ledger(device, session.backend_info, now_utc(), True, models,
                            ["provisional: calibrated in this session; the GAI-001 ledger has no valid session"])
            ledger.to_json(out / "ledger.json")
            preds = predict_all(cfg, out / "ledger.json", costs, rows, ks, device)
        else:
            preds = {"status": "UNTESTED", "reason": "no measured energy: the ledger cannot be calibrated"}
        (out / "predictions.json").write_text(json.dumps(preds, indent=1, default=float), encoding="utf-8")
        manifest["predictions_sha256"] = sha256_file(out / "predictions.json")
        manifest["predictions_frozen_utc"] = now_utc()
        log.info("predictions frozen: %s", manifest["predictions_sha256"])
        (out / "session.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        # 3. confirmatory
        _confirmatory_blocks(session, cfg, cells, ref, rng)
        session.close()
        manifest["measurement_finished_utc"] = now_utc()
        with (out / "windows.csv").open("rb") as src, gzip.open(out / "windows.csv.gz", "wb") as dst:
            dst.write(src.read())
        (out / "windows.csv").unlink()
        manifest["raw_windows_sha256"] = sha256_file(out / "windows.csv.gz")
        # 4. untimed checks
        from .untimed import run_untimed

        manifest["untimed"] = run_untimed(cfg, out, cells)
    manifest["finished_utc"] = now_utc()
    (out / "session.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()
