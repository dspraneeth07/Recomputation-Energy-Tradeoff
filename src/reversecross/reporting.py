"""metrics.json, numbers.tex and the figures, all built from the analysis result. Nothing here is typed by hand.

Every figure states what kind of evidence it shows: MEASURED (RAPL package energy, time), PREDICTED (ledger models,
written before the confirmatory blocks), THEORETICAL (analytic counts) or ESTIMATED (declared cache estimates).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

VERDICT = {"SUPPORTED": "supported", "REFUTED": "refuted", "AMBIGUOUS": "ambiguous"}
INK, MUTED, GRID = "#1f2328", "#57606a", "#d8dee4"
# Okabe-Ito, a colour-vision-deficiency-safe categorical palette, in fixed order
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
POLICY_COLOR = {"store": "#57606a", "selective": PALETTE[0], "block": PALETTE[1], "segment": PALETTE[2],
                "quadratic": PALETTE[5], "reconstruct": PALETTE[3]}
POLICY_LABEL = {"store": "store", "selective": "selective recompute", "block": "per-block checkpoint",
                "segment": "segment checkpoint", "quadratic": "quadratic recompute", "reconstruct": "reconstruct"}


def _iv(value, lo, hi, unit, tag=None) -> dict[str, Any]:
    d = {"value": value, "ci_low": lo, "ci_high": hi, "unit": unit}
    if tag:
        d["source_tag"] = tag
    return d


def _boot_mean(x: np.ndarray, rng, n: int = 10000) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    draws = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def build_metrics(res: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    mode = cfg["mode"]
    q = res["quality"]
    session = res["session"]
    backend = session.get("backend", {})
    tag = backend.get("source_tag") if q["measured"] else None
    h = res["hypotheses"]
    valid = q["valid"]
    status = "SMOKE_ONLY" if mode in ("smoke", "pilot") else ("COMPLETE" if valid else "INVALID_SESSION")
    verdict = VERDICT.get(h["H3"]["decision"]) if status == "COMPLETE" else None
    rng = np.random.default_rng(cfg["statistics"]["seed"])
    comps = res["comparisons"]
    conf = [c["id"] for c in comps if c["role"] == "confirmatory"]
    m = res["measured"]
    if q["measured"]:
        de = np.array([m[i]["de_j"]["value"] for i in conf])
        e_iv = _boot_mean(de, rng)
        unc = float(np.mean([(m[i]["de_j"]["ci_high"] - m[i]["de_j"]["ci_low"]) / 2 for i in conf]))
    else:
        e_iv, unc = (None, None, None), None
    dt = _boot_mean(np.array([m[i]["dt_s"]["value"] for i in conf]), rng)
    dF = float(np.mean([res["predictions"].get("deltas", {}).get(i, {}).get("flops", np.nan) for i in conf])) \
        if "deltas" in res["predictions"] else float(np.mean([res["costs"][c["cell"]]["flops"] - res["costs"][c["baseline"]]["flops"]
                                                             for c in comps if c["role"] == "confirmatory"]))
    peaks = [v.get("step_peak_increase") for k, v in res["untimed"].get("os_peak", {}).items() if k.endswith("-store")]
    peaks = [p for p in peaks if p is not None]
    rho = res.get("crossover", {}).get("rho_star")
    ev = res.get("evaluations", {}).get("nominal")
    instrument = backend.get("instrument", {})
    idle = q["confirmatory"]["idle_w"]
    metrics = {
        "schema_version": "1.0.0",
        "experiment_id": "GAI-003",
        "experiment_status": "EXECUTED_WITH_DIRECT_ENERGY" if q["measured"] else "EXECUTED_PROXY_ONLY",
        "status": status,
        "mode": mode,
        "verdict": verdict,
        "verdict_note": (None if verdict else "session invalid: " + "; ".join(q["reasons"]) if status == "INVALID_SESSION"
                         else f"H3 decision {h['H3']['decision']}" if status == "COMPLETE" else f"{mode} run: no verdict"),
        "criterion": {"statistic": "sign_agreement", "op": ">=", "threshold": cfg["statistics"]["sign_threshold"]},
        "test_statistic": {"name": "sign_agreement", "value": ev["agreement"] if ev else None,
                           "ci_low": ev["wilson95"][0] if ev else None, "ci_high": ev["wilson95"][1] if ev else None},
        "quantities": {
            "construct": _iv(*(rho if rho else [None, None, None]), "bytes/FLOP (rho* = a/b, nominal ledger)"),
            "energy_joules": _iv(*e_iv, "J per step (mean measured dE = E_recompute - E_store, 24 configurations)", tag),
            "task_performance": _iv(ev["agreement"] if ev else None, ev["wilson95"][0] if ev else None,
                                    ev["wilson95"][1] if ev else None, "sign agreement (nominal model, decisive configurations)"),
            "wall_time_seconds": _iv(*dt, "s per step (mean measured dT, 24 configurations)"),
            "flops": _iv(dF, None, None, "FLOP per step (mean extra FLOPs of recomputation, analytic)"),
            "peak_memory_bytes": _iv(float(np.mean(peaks)) if peaks else None, None, None,
                                     "B (mean operating-system peak increase of one step, store cells)"),
        },
        "energy": {"source_tag": tag, "kind": "measured" if tag else None, "boundary": cfg["energy"]["boundary"],
                   "sampling_interval_s": instrument.get("update_period_median_s"),
                   "idle_baseline_w": float(np.mean(idle)) if idle else None,
                   "drift_w": float(idle[-1] - idle[0]) if len(idle) > 1 else None, "uncertainty_j": unc},
        "environment": _environment(session),
        "replicates": _replicates(res),
        "session_quality": q,
        "hypothesis_verdicts": {k: v["decision"] for k, v in h.items()},
        "hypotheses": h,
        "ledger": _ledger_summary(res),
        "crossover": res.get("crossover"),
        "model_evaluation": {k: {kk: vv for kk, vv in v.items() if kk not in ("rows",)}
                             for k, v in res.get("evaluations", {}).items()},
        "reversible_evaluation": {k: {kk: vv for kk, vv in v.items() if kk not in ("rows",)}
                                  for k, v in res.get("reversible_evaluations", {}).items()},
        "measured_differences": res["measured"],
        "gai001_ledger": res.get("gai001"),
        "oracle_coefficients": res.get("oracle_coefficients"),
        "provenance": {"preregistration_sha256": session.get("preregistration_sha256"), "git": session.get("git"),
                       "predictions_sha256": session.get("predictions_sha256"),
                       "predictions_frozen_utc": session.get("predictions_frozen_utc"),
                       "raw_windows_sha256": session.get("raw_windows_sha256"),
                       "started_utc": session.get("started_utc"), "finished_utc": session.get("finished_utc")},
    }
    return metrics


def _environment(session: dict[str, Any]) -> dict[str, Any]:
    hw = session.get("hardware", {})
    return {"cpu_model": hw.get("cpu_model"), "llc_bytes": hw.get("llc_bytes"), "llc_source": hw.get("llc_source"),
            "caches": hw.get("caches"), "ram_bytes": hw.get("ram_bytes"), "logical_cpus": hw.get("logical_cpus"),
            "cpu_frequency_mhz": hw.get("cpu_frequency_mhz"), "torch": hw.get("torch"), "throughput": hw.get("throughput"),
            "platform": hw.get("platform"), "python": hw.get("python"), "threads": session.get("threads"),
            "pinned_cpus": session.get("pinned_cpus"), "priority": session.get("priority"),
            "versions": session.get("environment", {}).get("versions")}


def _replicates(res: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    blocks = sorted({b for cell in res["cells"].values() for b in cell})
    for b in blocks:
        out.append({"block": b, "seed": b, "idle_w": next((v[b]["idle_w"] for v in res["cells"].values() if b in v), None),
                    "net_j_per_step": {k: v[b]["net_j"] for k, v in res["cells"].items() if b in v}})
    return out


def _ledger_summary(res: dict[str, Any]) -> dict[str, Any] | None:
    led = res["session"].get("ledger_models") or None
    preds = res["predictions"]
    if "models" not in preds:
        return None
    out = {"rho_star": preds.get("crossover_rho_star"), "net_power_w": preds.get("net_power_w"),
           "time_model": preds.get("time_model"), "energy_roofline": preds.get("energy_roofline_model")}
    return {**out, **({"session_models": led} if led else {})}


# Numbers
def tex_number(value) -> str:
    return "n/a" if value is None else f"{value:.4g}"


MACROS = {"construct": "Construct", "energy_joules": "Energy", "task_performance": "Performance",
          "wall_time_seconds": "WallTime", "flops": "Flops", "peak_memory_bytes": "PeakMemory"}


def numbers_tex(metrics: dict[str, Any]) -> str:
    lines = ["% Generated from metrics.json by reversecross.reporting. Do not edit."]
    for key, macro in MACROS.items():
        q = metrics["quantities"][key]
        for field, suffix in (("value", ""), ("ci_low", "Low"), ("ci_high", "High")):
            lines.append(f"\\newcommand{{\\GAI{macro}{suffix}}}{{{tex_number(q[field])}}}")
    return "\n".join(lines) + "\n"


def write_outputs(res: dict[str, Any], cfg: dict[str, Any], folder: Path) -> dict[str, Any]:
    folder = Path(folder)
    metrics = build_metrics(res, cfg)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=1, default=_json), encoding="utf-8")
    (folder / "numbers.tex").write_text(numbers_tex(metrics), encoding="utf-8")
    (folder / "analysis.json").write_text(json.dumps({k: v for k, v in res.items() if k not in ("session", "cfg")},
                                                     indent=1, default=_json), encoding="utf-8")
    if res["quality"]["measured"] and "evaluations" in res:
        from .figures import make_figures

        make_figures(res, cfg, folder, folder / "figures")
    return metrics


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and math.isnan(o):
        return None
    return str(o)
