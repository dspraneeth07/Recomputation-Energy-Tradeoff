"""Simulated sessions and the pre-freeze dry run (preregistration, Section 11; task T3).

``make_session`` writes a complete session folder in the package's own format (windows.csv.gz with the package's
WINDOW_FIELDS, calibration_rows.json, ledger.json, predictions.json, costs.json, untimed.json, session.json) from
planted effects. Every record is marked as simulated (source tag ``simulated_rapl_pkg``); nothing is measured.

The calibration rows, the ledger fit, the predictions and the hybrid choices are produced by the package's own
functions (``measurement.calibration_rows``, ``calibration.fit_ledger``, ``predictions.predict_all``,
``predictions.hybrid_choices``), so the files have exactly the real structure. The nominal and cache-aware predicted
differences are then set to planted values, so that each scenario's expected labels follow from its construction.

``dry_run`` analyses every scenario with ``reversecross.analysis.analyze`` (through ``replication_analysis.run``),
classifies every attempt with the launcher's gate logic, applies the attempt rule to simulated attempt logs, compares
every obtained label with the expected one fixed below, and writes dryrun/dry_run_report.json.

    python -m replication.simulate_session
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import labels as L
from ._paths import REPLICATION_ROOT
from .launch_attempt import (check_torch_build, classify_attempt, code_gate, next_attempt, study_outcome,
                             SENSOR_REFUSAL_TEXT)
from .hashing import verify_digests
from .replication_analysis import frozen_config, replication_config, run as replication_run

from reversecross.calibration import fit_ledger, kernels  # noqa: E402
from reversecross.cells import cell_costs, comparisons, mlp_cells, rev_cells  # noqa: E402
from reversecross.measurement import WINDOW_FIELDS, calibration_rows  # noqa: E402
from reversecross.predictions import hybrid_choices, predict_all  # noqa: E402
from shared.reverse_cross import Ledger  # noqa: E402

DRYRUN_DATE = "2026-12-12"
SIM_SEED = 20261212
SOURCE_TAG = "simulated_rapl_pkg"
T0 = datetime(2026, 12, 12, 0, 0, 0, tzinfo=timezone.utc)

# Planted calibration coefficients (J per FLOP, J per byte, J per kernel) and net power (W).
PLANT = {"a_mm": 1.13e-10, "a_ew": 7.3e-9, "b_log": 2.0e-10, "b_dram": 5.17e-10, "k": 2.0e-7}
NET_POWER_W = 50.0
STORE_J = {"S1": 0.20, "S2": 0.30, "S3": 0.40, "S4": 0.50, "S5": 0.60, "S6": 0.80,
           "R1": 0.30, "R2": 0.50, "R3": 0.70}              # planted net energy per step of the store cell
STEP_POWER_W = 40.0                                          # planted net power of a training step
IDLE_W = (15.0, 16.5, 19.0, 16.3, 21.0, 20.8, 17.3, 13.4, 14.9)
REF_GROSS_J = 0.30                                           # reference kernel, gross J per call
PRED_REL = {"selective": -0.05, "block": 0.10, "segment": 0.08, "quadratic": 0.50, "reconstruct": 0.20}
MEAS_REL = {"selective": 0.10, "block": 0.20, "segment": 0.15, "reconstruct": 0.30}
QUAD_REL = {"S1": 0.8, "S2": 1.0, "S3": 1.3, "S4": 1.6, "S5": 2.0, "S6": 2.5}
REV_BLOCK_REL = 0.15
NOISE_SD = 0.02                                              # block-to-block s.d. of relative differences


@dataclass
class Scenario:
    name: str
    purpose: str
    expected: dict[str, str]                                 # hypothesis -> expected protocol label
    classes: dict[str, str] = field(default_factory=dict)    # config id -> agree | disagree | undecided
    h4_mode: str = "shape_effect"                            # shape_effect | none
    h5_mode: str = "refuted"                                 # refuted | supported | equivalent | inconclusive
    reconstruct_sign: int = 1
    reference_cv: float = 0.03
    foreign_cores: float = 0.6
    leak: bool = False
    drop_blocks: tuple[int, ...] = ()
    config_change: dict[str, Any] = field(default_factory=dict)
    expected_gate: str | None = None                         # None = VALID
    returncode: int = 0
    sensor_refused: bool = False
    expected_extra: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------------------------------- helpers
def _standardised(rng: np.random.Generator, n: int) -> np.ndarray:
    z = rng.standard_normal(n)
    z = z - z.mean()
    return z / z.std(ddof=1)


def _ids(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in comparisons(cfg)}


def default_classes(cfg: dict[str, Any]) -> dict[str, str]:
    """The original study's pattern: five selective configurations undecided, the selective one of S6 decisive
    against its prediction, every non-selective configuration decisive and agreeing (18 of 19)."""
    out = {}
    for c in comparisons(cfg):
        if c["role"] != "confirmatory":
            continue
        if c["policy"] == "selective":
            out[c["id"]] = "disagree" if c["shape"] == "S6" else "undecided"
        else:
            out[c["id"]] = "agree"
    return out


def with_changes(cfg: dict[str, Any], changes: dict[str, str]) -> dict[str, str]:
    base = default_classes(cfg)
    base.update(changes)
    return base


def _pred_rel(comp: dict[str, Any]) -> float:
    return PRED_REL["block"] if comp["family"] == "rev" and comp["policy"] == "block" else PRED_REL[comp["policy"]]


def _meas_mag(comp: dict[str, Any], h4_mode: str) -> float:
    if comp["family"] == "rev":
        return REV_BLOCK_REL if comp["policy"] == "block" else MEAS_REL["reconstruct"]
    if comp["policy"] == "quadratic":
        return QUAD_REL[comp["shape"]] if h4_mode == "shape_effect" else 1.2
    return MEAS_REL[comp["policy"]]


# --------------------------------------------------------------------------------------------- calibration
def simulate_calibration(cfg: dict[str, Any], rng: np.random.Generator, perm_rng: np.random.Generator,
                         llc: int, clock: list[float]) -> tuple[list[dict[str, Any]], list]:
    """Calibration windows for the ten microbenchmarks in shuffled order, as the package writes them."""
    m, c = cfg["measurement"], cfg["calibration"]
    ks = kernels(llc, c.get("scale", 1.0))
    rows: list[dict[str, Any]] = []
    for b in range(c["blocks"]):
        rows.append(_idle_row("calibration", b, m["idle_seconds"], clock))
        rows.extend(_reference_rows("calibration", b, m, None, clock))
        for position, i in enumerate(perm_rng.permutation(len(ks))):
            k = ks[i]
            f = k.features
            e_call = (PLANT["a_mm"] * f["f_mm"] + PLANT["a_ew"] * f["f_ew"] + PLANT["b_log"] * f["b_logical"]
                      + PLANT["b_dram"] * f["b_dram"] + PLANT["k"] * f["n_kernels"])
            s_call = e_call / NET_POWER_W
            for w in range(m["windows_per_cell"]):
                calls = max(1, int(round(m["calibration_seconds"] / s_call)))
                wall = calls * s_call
                energy = IDLE_W[b] * wall + calls * e_call * (1.0 + 0.01 * rng.standard_normal())
                rows.append(_row("calibration", b, "", position, k.name, k.group, w, wall, calls, 1, 0.6, energy,
                                 clock))
    rows.append(_idle_row("calibration", c["blocks"], m["idle_seconds"], clock))
    return rows, ks


def _stamp(clock: list[float]) -> str:
    return (T0 + timedelta(seconds=clock[0])).isoformat()


def _row(phase: str, block: int, seed: Any, order: Any, item: str, group: str, window: Any, wall: float,
         calls: int, steps_per_call: int, foreign: float, energy: float, clock: list[float]) -> dict[str, Any]:
    row = {"phase": phase, "block": block, "seed": seed, "order": order, "item": item, "group": group,
           "window": window, "wall_s": wall, "cpu_s": wall * 4, "calls": calls, "steps": calls * steps_per_call,
           "foreign_cores": foreign, "energy_total_j": energy, "label": "DIRECT_CPU_ENERGY", "source_tag": SOURCE_TAG,
           "started_utc": _stamp(clock)}
    clock[0] += wall
    return row


def _idle_row(phase: str, block: int, seconds: float, clock: list[float]) -> dict[str, Any]:
    p = IDLE_W[min(block, len(IDLE_W) - 1)]
    return _row(phase, block, "", "", "idle", "idle", "", seconds, int(seconds / 0.05), 0, 0.5, p * seconds, clock)


def _reference_rows(phase: str, block: int, m: dict[str, Any], z: np.ndarray | None, clock: list[float],
                    cv: float = 0.0, foreign: float = 0.6) -> list[dict[str, Any]]:
    out = []
    for k in range(m["reference_windows"]):
        calls = 800
        f = 1.0 + (cv * z[k] if z is not None else 0.003 * (k - 1))
        out.append(_row(phase, block, "", "", "reference", "reference", k, m["reference_seconds"], calls, 0, foreign,
                        calls * REF_GROSS_J * f, clock))
    return out


# ------------------------------------------------------------------------------------------------ predictions
def base_predictions(cfg: dict[str, Any], folder: Path, seed: int = SIM_SEED) -> dict[str, Any]:
    """Calibration windows, calibration rows, ledger and predictions, made once and shared by every scenario."""
    folder.mkdir(parents=True, exist_ok=True)
    llc = int(cfg["llc_fallback_bytes"])
    rng = np.random.default_rng(seed)
    perm_rng = np.random.default_rng(cfg["statistics"]["seed"])
    clock = [0.0]
    cal_rows, ks = simulate_calibration(cfg, rng, perm_rng, llc, clock)
    for r in cal_rows:          # calibration_rows reads the csv strings the package writes
        r.update({k: ("" if v is None else str(v)) for k, v in r.items()})
    rows = calibration_rows(cal_rows, ks)
    cells = mlp_cells(cfg) + rev_cells(cfg)
    costs = {c.id: cell_costs(c, llc) for c in cells}
    models = fit_ledger(rows, cfg["calibration"]["bootstrap"], cfg["statistics"]["seed"])
    device = {"cpu_model": "SIMULATED CPU", "threads": cfg["threads"], "llc_bytes": llc, "pinned_cpus": [0, 1, 10, 11],
              "torch": "2.14.0+cu130", "blas": "simulated"}
    backend = {"label": "DIRECT_CPU_ENERGY", "source_tag": SOURCE_TAG, "simulated": True}
    Ledger(device, backend, _stamp(clock), True, models, ["simulated ledger for the dry run"]).to_json(
        folder / "ledger.json")
    preds = predict_all(cfg, folder / "ledger.json", costs, rows, ks, device)
    return {"cal_windows": cal_rows, "calibration_rows": rows, "costs": costs, "predictions": preds,
            "clock_after_calibration": clock[0], "ledger_text": (folder / "ledger.json").read_text(encoding="utf-8")}


def _greedy_signs(values: list[float]) -> list[int]:
    """Signs s_i that keep sum(s_i * v_i) close to zero (largest first)."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    s, total = [0] * len(values), 0.0
    for i in order:
        s[i] = -1 if total > 0 else 1
        total += s[i] * values[i]
    return s


def plant_predictions(base: dict[str, Any], cfg: dict[str, Any], measured_mean: dict[str, float],
                      h5_mode: str) -> dict[str, Any]:
    """Set the nominal and cache-aware predicted differences (J) to planted values and recompute the hybrid choices."""
    preds = json.loads(json.dumps(base["predictions"]))
    comps = comparisons(cfg)
    conf = [c for c in comps if c["role"] == "confirmatory"]
    en = {}
    for c in comps:
        e_s = STORE_J[c["shape"]]
        pn = _pred_rel(c) * e_s
        preds["models"]["nominal"][c["id"]]["energy_difference"].update(
            {"value": pn, "ci_low": pn - 0.02 * abs(pn), "ci_high": pn + 0.02 * abs(pn)})
        en[c["id"]] = pn - measured_mean[c["id"]]
    mags = [abs(en[c["id"]]) for c in conf]
    signs = dict(zip([c["id"] for c in conf], _greedy_signs(mags)))
    for c in comps:
        i, e = c["id"], en[c["id"]]
        if h5_mode == "refuted":
            ec = 3.0 * e
        elif h5_mode == "supported":
            ec = e / 3.0
        else:
            f = 1e-3 if h5_mode == "equivalent" else 0.9
            s = signs.get(i, 1)
            ec = np.sign(e) * abs(e) * (1.0 + s * f)
        pc = measured_mean[i] + float(ec)
        preds["models"]["cache_aware"][i]["energy_difference"].update(
            {"value": pc, "ci_low": pc - 0.02 * abs(pc), "ci_high": pc + 0.02 * abs(pc)})
    preds["hybrid"] = hybrid_choices(cfg, base["costs"], preds)
    return preds


# ------------------------------------------------------------------------------------------------- the session
def relative_effects(sc: Scenario, cfg: dict[str, Any], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Planted per-block relative differences r_{c,b} = dE_{c,b} / E_store for every comparison."""
    n = cfg["blocks"]
    out = {}
    alt = np.array([1.0 if b % 2 == 0 else -1.0 for b in range(n)])
    shape_u = {s["id"]: 0.01 * (k + 1) for k, s in enumerate(cfg["mlp_shapes"])}
    for c in comparisons(cfg):
        mag = _meas_mag(c, sc.h4_mode)
        if c["role"] == "confirmatory":
            cls = sc.classes[c["id"]]
            p = np.sign(_pred_rel(c))
            mean = p * mag if cls == "agree" else -p * mag if cls == "disagree" else 0.0
        elif c["policy"] == "reconstruct":
            mean = sc.reconstruct_sign * mag
        else:
            mean = mag
        if c["role"] == "confirmatory" and sc.h4_mode == "none":
            noise = shape_u[c["shape"]] * alt          # equal row means: no shape effect at all
        else:
            noise = NOISE_SD * _standardised(rng, n)
        out[c["id"]] = mean + noise
    return out


def make_session(folder: Path, sc: Scenario, base: dict[str, Any], seed: int = SIM_SEED) -> dict[str, Any]:
    """Write one simulated session folder for scenario ``sc``; returns the planted means (J)."""
    cfg = frozen_config()
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 1)
    m = cfg["measurement"]
    rel = relative_effects(sc, cfg, rng)
    comps = comparisons(cfg)
    by_cell: dict[str, tuple[str, str]] = {c["cell"]: (c["id"], c["shape"]) for c in comps}
    measured_mean = {c["id"]: float(np.mean(rel[c["id"]])) * STORE_J[c["shape"]] for c in comps}
    preds = plant_predictions(base, cfg, measured_mean, sc.h5_mode)
    (folder / "costs.json").write_text(json.dumps(base["costs"], indent=1), encoding="utf-8")
    (folder / "calibration_rows.json").write_text(json.dumps(base["calibration_rows"], indent=1), encoding="utf-8")
    (folder / "ledger.json").write_text(base["ledger_text"], encoding="utf-8")
    (folder / "predictions.json").write_text(json.dumps(preds, indent=1, default=float), encoding="utf-8")
    pred_sha = hashlib.sha256((folder / "predictions.json").read_bytes()).hexdigest()
    clock = [base["clock_after_calibration"]]
    frozen = _stamp(clock)
    clock[0] += 60.0                                   # the ledger fit and the predictions take time
    rows = [dict(r) for r in base["cal_windows"]]
    perm_rng = np.random.default_rng(cfg["statistics"]["seed"])
    for _ in range(cfg["calibration"]["blocks"]):     # replay the calibration permutations, as run_session does
        perm_rng.permutation(10)
    cells = mlp_cells(cfg) + rev_cells(cfg)
    nref = cfg["blocks"] * m["reference_windows"]
    zref = _standardised(np.random.default_rng(seed + 2), nref)
    for b in range(cfg["blocks"]):
        order = perm_rng.permutation(len(cells))
        if b in sc.drop_blocks:
            continue
        rows.append(_idle_row("confirmatory", b, m["idle_seconds"], clock))
        rows.extend(_reference_rows("confirmatory", b, m, zref[b * m["reference_windows"]:], clock,
                                    cv=sc.reference_cv, foreign=sc.foreign_cores))
        for position, i in enumerate(order):
            cell = cells[i]
            e_store = STORE_J[cell.shape]
            if cell.policy == "store":
                e = e_store
            else:
                cid, _ = by_cell[cell.id]
                e = e_store * (1.0 + rel[cid][b])
            t_step = max(e, 0.05 * e_store) / STEP_POWER_W
            for w in range(m["windows_per_cell"]):
                steps = max(1, int(round(m["window_seconds"] / t_step)))
                wall = steps * t_step
                rows.append(_row("confirmatory", b, b, position, cell.id, cell.family, w, wall, steps, 1,
                                 sc.foreign_cores, IDLE_W[b] * wall + steps * e, clock))
    rows.append(_idle_row("confirmatory", cfg["blocks"], m["idle_seconds"], clock))
    if sc.leak:
        first = min(r["started_utc"] for r in rows if r["phase"] == "confirmatory")
        frozen = (datetime.fromisoformat(first) + timedelta(seconds=60)).isoformat()
    with gzip.open(folder / "windows.csv.gz", "wt", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=WINDOW_FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in WINDOW_FIELDS})
    (folder / "untimed.json").write_text(json.dumps(simulated_untimed(cfg, base["costs"]), indent=1), encoding="utf-8")
    session_cfg = json.loads(json.dumps(cfg))
    for k, v in sc.config_change.items():
        session_cfg[k] = v
    manifest = {"started_utc": T0.isoformat(), "config": session_cfg, "preregistration_sha256": "SIMULATED",
                "git": {"simulated": True}, "environment": {"simulated": True}, "threads": cfg["threads"],
                "pinned_cpus": [0, 1, 10, 11], "priority": "high",
                "hardware": {"cpu_model": "SIMULATED CPU", "llc_bytes": cfg["llc_fallback_bytes"]},
                "backend": {"label": "DIRECT_CPU_ENERGY", "source_tag": SOURCE_TAG, "simulated": True},
                "calibration_finished_utc": frozen, "predictions_sha256": pred_sha, "predictions_frozen_utc": frozen,
                "measurement_finished_utc": _stamp(clock),
                "raw_windows_sha256": hashlib.sha256((folder / "windows.csv.gz").read_bytes()).hexdigest(),
                "finished_utc": _stamp(clock), "simulated": True, "scenario": sc.name}
    (folder / "session.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return measured_mean


def simulated_untimed(cfg: dict[str, Any], costs: dict[str, Any]) -> dict[str, Any]:
    """Untimed checks in the package's structure, with planted values."""
    r = cfg["reconstruction"]
    rec = []
    for dt in r["dtypes"]:
        for depth in r["depths"]:
            for width in r["widths"]:
                for scale in r["scales"]:
                    for seed in r["seeds"]:
                        err = (1e-7 if dt == "float32" else 1e-16) * depth * scale
                        rec.append({"dtype": dt, "depth": depth, "width": width, "scale": scale, "seed": seed,
                                    "max_abs": err, "rel_l2": err, "exact_elements": 0.5})
    ids = list(costs)
    return {"os_peak": {i: {"rss_before": 0, "peak_before": 0, "peak_after": 0,
                            "step_peak_increase": int(costs[i]["saved_activation_bytes"]) + 2 ** 20,
                            "measure": "simulated"} for i in ids},
            "profiler": {i: {"matmul_flops": costs[i]["f_mm"], "top_level_aten_ops": 100} for i in ids},
            "gradients": {i: {"max_abs_diff": 0.0, "max_abs_grad": 1.0, "relative": 0.0} for i in ids},
            "reconstruction": rec,
            "quality": {i: {"final_train_loss": 0.01, "val_accuracy": 1.0} for i in ids}}


# ------------------------------------------------------------------------------------------------- scenarios
def scenarios(cfg: dict[str, Any]) -> list[Scenario]:
    ids = _ids(cfg)
    nonsel = [i for i, c in ids.items() if c["role"] == "confirmatory" and c["policy"] != "selective"]
    sel = [i for i, c in ids.items() if c["role"] == "confirmatory" and c["policy"] == "selective"]
    inv = {h: L.INV for h in ("H3", "H4", "H5", "H6", "H7")}
    return [
        Scenario("S01_original_pattern", "18 of 19 decisive agree, one sign only; shape effect; cache model worse",
                 {"H3": L.SUP, "H4": L.SUP, "H5": L.REF, "H6": L.SUP, "H7": L.SUP}, default_classes(cfg),
                 expected_extra={"both_measured_signs_present": False, "R1": L.SUP, "R2": L.SUP, "R3_all": L.SUP,
                                 "R5_overlaps": True, "X3_equivalent_count": 5,
                                 "multiplicity": {"H4": L.SUP, "H5": L.REF, "H7": L.SUP}}),
        Scenario("S02_h3_refuted", "12 of 19 decisive disagree (Wilson upper bound below 0.8)", {"H3": L.REF},
                 with_changes(cfg, {i: "disagree" for i in nonsel[:11]})),
        Scenario("S03_h3_inconclusive", "14 of 19 agree (A below 0.8, Wilson upper bound above 0.8)",
                 {"H3": L.INC}, with_changes(cfg, {i: "disagree" for i in nonsel[:4]})),
        Scenario("S04_h3_not_identifiable", "14 of 24 decisive (below 60%)", {"H3": L.NID},
                 with_changes(cfg, {**{i: "undecided" for i in sel}, **{i: "undecided" for i in nonsel[:4]}})),
        Scenario("S05_h3_both_signs", "24 decisive, both measured signs, all agree", {"H3": L.SUP},
                 with_changes(cfg, {i: "agree" for i in sel}),
                 expected_extra={"both_measured_signs_present": True}),
        Scenario("S06_h4_refuted", "no shape effect for any policy (equal shape means in every block)",
                 {"H3": L.SUP, "H4": L.REF}, with_changes(cfg, {i: "undecided" for i in sel}), h4_mode="none"),
        Scenario("S07_h5_supported", "cache-aware errors one third of nominal errors", {"H5": L.SUP},
                 default_classes(cfg), h5_mode="supported"),
        Scenario("S08_h5_equivalent", "MAE difference within +-0.05 mean |dE|", {"H5": L.EQV},
                 default_classes(cfg), h5_mode="equivalent"),
        Scenario("S09_h5_inconclusive", "MAE difference interval contains zero, wider than the bounds",
                 {"H5": L.INC}, default_classes(cfg), h5_mode="inconclusive"),
        Scenario("S10_h6_refuted", "reconstruction cheaper than store on every reversible shape", {"H6": L.REF},
                 default_classes(cfg), reconstruct_sign=-1),
        Scenario("S11_reference_cv_invalid", "confirmatory reference CV 0.15 (gate G4)", inv, default_classes(cfg),
                 reference_cv=0.15, expected_gate="G4"),
        Scenario("S12_foreign_load_invalid", "median foreign load 12 cores (gate G5)", inv, default_classes(cfg),
                 foreign_cores=12.0, expected_gate="G5"),
        Scenario("S13_prediction_leakage", "predictions frozen after the first confirmatory window",
                 {"H3": L.NID, "H4": L.SUP, "H5": L.NID, "H6": L.SUP, "H7": L.NID}, default_classes(cfg), leak=True),
        Scenario("S14_incomplete", "two confirmatory blocks missing after a crash (gate G6)", {},
                 default_classes(cfg), drop_blocks=(6, 7), expected_gate="G6", returncode=1),
        Scenario("S15_config_diff", "session ran with 7 blocks instead of the frozen 8 (config-diff guard)", {},
                 default_classes(cfg), config_change={"blocks": 7}, expected_extra={"status": "REFUSED_CONFIG_DIFF"}),
        Scenario("S16_sensor_refused", "sensor validation refused before any window (gate G3)", {},
                 default_classes(cfg), expected_gate="G3", returncode=1, sensor_refused=True),
    ]


def _check(name: str, expected: Any, obtained: Any) -> dict[str, Any]:
    return {"check": name, "expected": expected, "obtained": obtained, "result": "PASS" if expected == obtained else
            "FAIL"}


def run_scenario(sc: Scenario, base: dict[str, Any], root: Path) -> dict[str, Any]:
    cfg, rcfg = frozen_config(), replication_config()
    folder = root / sc.name
    checks: list[dict[str, Any]] = []
    if sc.sensor_refused:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "costs.json").write_text(json.dumps(base["costs"]), encoding="utf-8")
        log = f"RuntimeError: {SENSOR_REFUSAL_TEXT}: simulated"
        cls = classify_attempt(folder, sc.returncode, cfg, rcfg, log)
        checks.append(_check("gate", sc.expected_gate or "VALID", cls["gate"] or "VALID"))
        return {"scenario": sc.name, "purpose": sc.purpose, "checks": checks}
    make_session(folder, sc, base)
    cls = classify_attempt(folder, sc.returncode, cfg, rcfg)
    checks.append(_check("gate", sc.expected_gate or "VALID", cls["gate"] or "VALID"))
    if sc.expected_gate == "G6":
        return {"scenario": sc.name, "purpose": sc.purpose, "checks": checks}
    res = replication_run(folder, cfg, rcfg, with_sensitivity=bool(sc.expected_extra))
    if "status" in sc.expected_extra:
        checks.append(_check("status", sc.expected_extra["status"], res["status"]))
        return {"scenario": sc.name, "purpose": sc.purpose, "checks": checks}
    attempt_valid = cls["verdict"] == "VALID"
    for h, want in sc.expected.items():
        checks.append(_check(h, want, res["labels"][h]))
    ex = sc.expected_extra
    if "both_measured_signs_present" in ex:
        checks.append(_check("both_measured_signs_present", ex["both_measured_signs_present"],
                             res["H3_detail"]["both_measured_signs_present"]))
    if "R1" in ex:
        checks.append(_check("R1", ex["R1"], res["R1"]["protocol_label"]))
        checks.append(_check("R2", ex["R2"], res["R2"]["protocol_label"]))
        checks.append(_check("R3 (all eight)", ex["R3_all"],
                             ex["R3_all"] if all(r["protocol_label"] == ex["R3_all"] for r in res["R3"]) else
                             sorted({r["protocol_label"] for r in res["R3"]})))
        checks.append(_check("R5 overlaps", ex["R5_overlaps"], res["R5"]["overlaps"]))
        checks.append(_check("X3 equivalent count", ex["X3_equivalent_count"],
                             sum(v["equivalent"] for v in res["X3_selective_equivalence"].values())))
        ms = res["multiplicity_sensitivity"]
        for h, want in ex["multiplicity"].items():
            checks.append(_check(f"multiplicity {h}", want, ms[h]["label"]))
        checks.append(_check("H5 bootstrap replay equals analyze", True, ms["H5"]["replayed_95_ci_matches_analyze"]))
    if attempt_valid and res.get("consistent_with_package"):
        checks.append(_check("labels consistent with package decisions", True,
                             all(res["consistent_with_package"].values())))
    return {"scenario": sc.name, "purpose": sc.purpose, "labels": res.get("labels"),
            "h3_detail": {k: res["H3_detail"][k] for k in ("decisive", "agreement", "wilson95")},
            "h5_equivalence": {k: res["H5_equivalence"][k] for k in ("ci_j", "bound_j")}, "checks": checks}


def attempt_rule_checks() -> list[dict[str, Any]]:
    """The attempt rule on simulated attempt logs, the code gate and the study-level label."""
    R = lambda k, g: {"attempt": k, "verdict": "REFUSED", "gate": g}  # noqa: E731
    V = lambda k: {"attempt": k, "verdict": "VALID", "gate": None}    # noqa: E731
    out = [
        _check("A1 no attempt yet -> attempt 1", 1, next_attempt([])["attempt"]),
        _check("A2 refused by G4 -> attempt 2", 2, next_attempt([R(1, "G4")])["attempt"]),
        _check("A3 refused then valid -> none; attempt 2 confirmatory", (None, 2),
               (next_attempt([R(1, "G4"), V(2)])["attempt"], study_outcome([R(1, "G4"), V(2)])["attempt"])),
        _check("A4 three refusals -> none; INVALID EXPERIMENT", (None, "INVALID_EXPERIMENT", L.INV),
               (next_attempt([R(1, "G3"), R(2, "G6"), R(3, "G5")])["attempt"],
                study_outcome([R(1, "G3"), R(2, "G6"), R(3, "G5")])["status"],
                L.study_label([None, None, None], True))),
        _check("A5 first attempt valid -> none", None, next_attempt([V(1)])["attempt"]),
        _check("A6 code gate: frozen digests match", [], verify_digests()),
        _check("A7 code gate: a changed digest blocks the launch", 1,
               len(verify_digests({"config.yaml": "0" * 64}))),
        _check("A8 torch build check on this machine", True, check_torch_build("2.14.0+cu130")["ok"]),
        _check("A9 study label from the first valid attempt", L.SUP, L.study_label([None, L.SUP], False)),
        _check("A10 code gate refuses a launch outside the public repository", (False, True),
               (code_gate("2.14.0+cu130", "2.14.0+cu130", layout="monorepo")["ok"],
                "run from the public repository" in code_gate("2.14.0+cu130", "2.14.0+cu130",
                                                              layout="monorepo")["layout_refusal"])),
    ]
    return out


def dry_run(report_path: Path | None = None) -> dict[str, Any]:
    cfg = frozen_config()
    report_path = report_path or (REPLICATION_ROOT / "dryrun" / "dry_run_report.json")
    with tempfile.TemporaryDirectory(prefix="gai003_dryrun_") as tmp:
        root = Path(tmp)
        base = base_predictions(cfg, root / "_base")
        results = [run_scenario(sc, base, root) for sc in scenarios(cfg)]
    rule = attempt_rule_checks()
    n_checks = sum(len(r["checks"]) for r in results) + len(rule)
    n_fail = sum(c["result"] == "FAIL" for r in results for c in r["checks"]) + sum(c["result"] == "FAIL" for c in rule)
    report = {"study": "E2AGI GAI-003 ReverseCross replication", "date": DRYRUN_DATE, "data": "SIMULATED, no measurement",
              "seed": SIM_SEED, "config": "config.yaml (unchanged) + replication/config.replication.yaml",
              "scenarios": [{"scenario": r["scenario"], "purpose": r["purpose"],
                             "result": "PASS" if all(c["result"] == "PASS" for c in r["checks"]) else "FAIL",
                             **({"labels": r["labels"], "h3_detail": r["h3_detail"],
                                 "h5_equivalence": r["h5_equivalence"]} if "h3_detail" in r else {}),
                             "checks": r["checks"]} for r in results],
              "attempt_rule": {"result": "PASS" if all(c["result"] == "PASS" for c in rule) else "FAIL",
                               "checks": rule},
              "summary": {"scenarios": len(results),
                          "scenarios_passed": sum(all(c["result"] == "PASS" for c in r["checks"]) for r in results),
                          "checks": n_checks, "failed_checks": n_fail,
                          "result": "PASS" if n_fail == 0 else "FAIL"}}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


def main() -> int:
    rep = dry_run()
    print(json.dumps(rep["summary"], indent=1))
    for s in rep["scenarios"]:
        print(f"{s['result']}  {s['scenario']}")
        for c in s["checks"]:
            if c["result"] == "FAIL":
                print("   FAIL", c)
    print(f"{rep['attempt_rule']['result']}  attempt rule ({len(rep['attempt_rule']['checks'])} checks)")
    return 0 if rep["summary"]["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
