"""Predictions written before any confirmatory window: every ledger model for every comparison, the hardware-aware
time-times-power model, and the strategy each hybrid policy picks under each memory budget.

Nothing here reads a confirmatory measurement; `run_session` hashes the file before the confirmatory blocks start.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import _paths  # noqa: F401
from .calibration import model_rows
from .cells import comparison_delta, comparisons, mlp_cells, rev_cells
from shared.reverse_cross import MODEL_FEATURES, ReverseCrossPredictor, fit_models

HYBRID_MODELS = ("nominal", "cache_aware")


def _time_power(rows: list[dict[str, Any]], n_boot: int, seed: int):
    """A cache-aware model of time per call, and the net power of the calibration kernels, per bootstrap draw."""
    feats = MODEL_FEATURES["cache_aware"]
    design = {k: np.array([r["features"][k] for r in rows], dtype=float) for k in feats}
    t = np.array([r["s_per_call"] for r in rows], dtype=float)
    blocks = np.array([r["block"] for r in rows])
    tm = fit_models(design, t, blocks, {"time": (feats, np.ones(len(rows), dtype=bool))}, n_boot, seed)["time"]
    rng = np.random.default_rng(seed + 1)
    ub = np.unique(blocks)
    joules = np.array([r["net_j_per_call"] for r in rows])

    def power(sel):
        return float(joules[sel].sum() / t[sel].sum())
    p_point = power(np.ones(len(rows), dtype=bool))
    p_draws = []
    for _ in range(n_boot):
        pick = rng.choice(ub, size=len(ub), replace=True)
        p_draws.append(power(np.concatenate([np.flatnonzero(blocks == b) for b in pick])))
    return tm, p_point, np.array(p_draws)


def predict_all(cfg: dict[str, Any], ledger_path: Path, costs: dict[str, Any], rows: list[dict[str, Any]], ks,
                device: dict[str, Any]) -> dict[str, Any]:
    level = cfg["statistics"]["sign_interval"]
    comps = comparisons(cfg)
    deltas = {c["id"]: comparison_delta(costs, c) for c in comps}
    out: dict[str, Any] = {"ledger": str(Path(ledger_path).name), "models": {}, "deltas": deltas,
                           "comparisons": comps, "interval": level}
    for name in MODEL_FEATURES:
        pred = ReverseCrossPredictor.from_ledger(ledger_path, name, device=device)
        pred.interval = level
        out["models"][name] = {c["id"]: pred.predict(delta=deltas[c["id"]], workload_metadata=c).to_dict()
                               for c in comps}
        if name == "nominal":
            out["crossover_rho_star"] = list(pred.crossover())
    # hardware-aware: calibrated time model x net power
    tm, p_point, p_draws = _time_power(rows, cfg["calibration"]["bootstrap"], cfg["statistics"]["seed"])
    q = (1 - level) / 2
    hw = {}
    samples = np.asarray(tm.samples)
    for c in comps:
        x = np.array([deltas[c["id"]][f] for f in tm.features])
        dt_point = float(np.dot(tm.coef, x))
        draws = (samples @ x) * p_draws[: len(samples)]
        lo, hi = float(np.quantile(draws, q)), float(np.quantile(draws, 1 - q))
        sign = 1 if lo > 0 else -1 if hi < 0 else 0
        hw[c["id"]] = {"energy_difference": {"value": dt_point * p_point, "ci_low": lo, "ci_high": hi,
                                             "kind": "PREDICTED", "unit": "J", "source": "time_model_x_net_power"},
                       "predicted_dt_s": dt_point, "sign": sign}
    out["models"]["hardware_time_power"] = hw
    out["time_model"] = {"features": tm.features, "coef": tm.coef, "fit": tm.fit}
    out["models"]["energy_roofline"], out["energy_roofline_model"] = _energy_roofline(cfg, rows, comps, deltas, tm, level)
    out["net_power_w"] = {"value": p_point, "ci_low": float(np.quantile(p_draws, q)),
                          "ci_high": float(np.quantile(p_draws, 1 - q))}
    out["hybrid"] = hybrid_choices(cfg, costs, out)
    return out


def _energy_roofline(cfg, rows, comps, deltas, tm, level):
    """Choi et al. (2013): E = a W + b Q + pi0 T, with Q the DRAM traffic. Fitted on the calibration kernels with
    their measured time; applied with the time difference predicted by the calibrated time model."""
    feats = ("flops", "b_dram", "time")
    design = {"flops": np.array([r["features"]["flops"] for r in rows], dtype=float),
              "b_dram": np.array([r["features"]["b_dram"] for r in rows], dtype=float),
              "time": np.array([r["s_per_call"] for r in rows], dtype=float)}
    energy = np.array([r["net_j_per_call"] for r in rows], dtype=float)
    blocks = np.array([r["block"] for r in rows])
    m = fit_models(design, energy, blocks, {"energy_roofline": (feats, np.ones(len(rows), dtype=bool))},
                   cfg["calibration"]["bootstrap"], cfg["statistics"]["seed"] + 2)["energy_roofline"]
    es, ts = np.asarray(m.samples), np.asarray(tm.samples)
    n = min(len(es), len(ts))
    q = (1 - level) / 2
    preds = {}
    for c in comps:
        d = deltas[c["id"]]
        xt = np.array([d[f] for f in tm.features])
        dt_point, dt_draws = float(np.dot(tm.coef, xt)), ts[:n] @ xt
        point = m.coef[0] * d["flops"] + m.coef[1] * d["b_dram"] + m.coef[2] * dt_point
        draws = es[:n, 0] * d["flops"] + es[:n, 1] * d["b_dram"] + es[:n, 2] * dt_draws
        lo, hi = float(np.quantile(draws, q)), float(np.quantile(draws, 1 - q))
        preds[c["id"]] = {"energy_difference": {"value": float(point), "ci_low": lo, "ci_high": hi, "kind": "PREDICTED",
                                                "unit": "J", "source": "energy_roofline"},
                          "sign": 1 if lo > 0 else -1 if hi < 0 else 0}
    return preds, {"features": list(feats), "coef": m.coef, "fit": m.fit}


def hybrid_choices(cfg: dict[str, Any], costs: dict[str, Any], preds: dict[str, Any]) -> dict[str, Any]:
    """For every family, memory budget and hybrid model: the policy chosen per shape (cheapest predicted among
    policies whose saved activations fit the budget), and the fixed policies that fit the budget on every shape."""
    comps = {(c["shape"], c["policy"]): c["id"] for c in preds["comparisons"]}
    fams = {"mlp": (cfg["mlp_shapes"], ["store"] + list(cfg["recompute_policies"])),
            "rev": (cfg["reversible_shapes"], ["store", "block", "reconstruct"])}
    out: dict[str, Any] = {}
    for fam, (shapes, policies) in fams.items():
        for budget in cfg["hybrid"]["budgets_bytes"]:
            fits = {s["id"]: [p for p in policies if costs[f"{s['id']}-{p}"]["saved_activation_bytes"] <= budget]
                    for s in shapes}
            fixed = [p for p in policies if all(p in fits[s["id"]] for s in shapes)]
            for model in HYBRID_MODELS:
                choice = {}
                for s in shapes:
                    def predicted(p, sid=s["id"]):
                        if p == "store":
                            return 0.0
                        return preds["models"][model][comps[(sid, p)]]["energy_difference"]["value"]
                    options = fits[s["id"]]
                    choice[s["id"]] = min(options, key=predicted) if options else None
                out[f"{fam}|{budget}|{model}"] = {"family": fam, "budget_bytes": budget, "model": model,
                                                  "choice": choice, "fixed_feasible": fixed,
                                                  "feasible": all(v is not None for v in choice.values())}
    return out
