"""Analysis of one session against the preregistered rules (PREREGISTRATION.md).

Measured outcome of a comparison: for every block b, dE_b = e(cell, b) - e(store, b), where e is net CPU package
energy per training step (window energy minus the block's idle power x duration, divided by steps, averaged over
the cell's windows). The 95% interval is Student's t over the blocks (df = blocks - 1). The measured sign is +1 or
-1 when the interval excludes zero and 0 (ambiguous) otherwise.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from . import _paths  # noqa: F401
from ._paths import EXPERIMENT_ROOT
from shared.reverse_cross import Comparison, EnergyValue, sign_accuracy, wilson

PRIMARY = "nominal"
MODEL_ORDER = ["nominal", "flops_only", "bytes_only", "cache_aware", "cache_aware_no_dispatch", "cache_aware_no_dram",
               "hardware_time_power", "energy_roofline"]
MODEL_LABELS = {"nominal": "FLOPs + bytes (ReverseCross, H3)", "flops_only": "FLOPs only", "bytes_only": "bytes only",
                "cache_aware": "cache-aware (H5)", "cache_aware_no_dispatch": "cache-aware, no dispatch term",
                "cache_aware_no_dram": "cache-aware, no DRAM term", "hardware_time_power": "time model x net power",
                "energy_roofline": "energy roofline (Choi et al.)", "gai001_ledger": "GAI-001 ledger (invalid session)",
                "runtime_only": "measured runtime x power (post hoc)", "oracle_in_sample": "fitted oracle (in sample)",
                "oracle_loso": "fitted oracle (leave one shape out)"}


def read_windows(folder: Path) -> list[dict[str, Any]]:
    path = folder / "windows.csv.gz"
    opener = gzip.open if path.exists() else open
    path = path if path.exists() else folder / "windows.csv"
    with opener(path, "rt", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def t_interval(x: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    if len(x) < 2:
        return m, float("nan"), float("nan")
    half = float(stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return m, m - half, m + half


def sign_of(lo: float, hi: float) -> int:
    return 1 if lo > 0 else -1 if hi < 0 else 0


def session_quality(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    measured = all(r["energy_total_j"] != "" for r in rows if r["item"] == "reference")
    for phase in ("calibration", "confirmatory"):
        ref = [r for r in rows if r["phase"] == phase and r["item"] == "reference"]
        if measured and ref:
            per_call = np.array([float(r["energy_total_j"]) / int(r["calls"]) for r in ref])
            cv = float(per_call.std(ddof=1) / per_call.mean())
        else:
            cv = None
        idle = [float(r["energy_total_j"]) / float(r["wall_s"]) for r in rows
                if r["phase"] == phase and r["item"] == "idle" and r["energy_total_j"] != ""]
        out[phase] = {"reference_cv": cv, "idle_w": idle,
                      "idle_mean_w": float(np.mean(idle)) if idle else None}
    work = [float(r["foreign_cores"]) for r in rows if r["item"] not in ("idle",)]
    out["median_foreign_cores"] = float(np.median(work)) if work else None
    out["max_foreign_cores"] = float(np.max(work)) if work else None
    lim = cfg["stability"]
    reasons = []
    for phase in ("calibration", "confirmatory"):
        cv = out[phase]["reference_cv"]
        if cv is not None and cv > lim["max_reference_cv"]:
            reasons.append(f"{phase} reference CV {cv:.3f} exceeds {lim['max_reference_cv']}")
    if out["median_foreign_cores"] is not None and out["median_foreign_cores"] > lim["max_median_foreign_cores"]:
        reasons.append("median foreign load exceeds the limit")
    out["measured"] = measured
    out["valid"] = measured and not reasons
    out["reasons"] = reasons if measured else ["no measured energy"]
    return out


def cell_values(rows: list[dict[str, Any]]) -> dict[str, dict[int, dict[str, float]]]:
    """Net J per step and seconds per step, per cell and block (confirmatory phase)."""
    idle = {int(r["block"]): float(r["energy_total_j"]) / float(r["wall_s"])
            for r in rows if r["phase"] == "confirmatory" and r["item"] == "idle" and r["energy_total_j"] != ""}
    acc: dict[str, dict[int, list[tuple[float | None, float, float]]]] = {}
    for r in rows:
        if r["phase"] != "confirmatory" or r["item"] in ("idle", "reference"):
            continue
        b, steps = int(r["block"]), int(r["steps"])
        wall = float(r["wall_s"])
        e = None
        gross = None
        if r["energy_total_j"] != "":
            gross = float(r["energy_total_j"]) / steps
            e = (float(r["energy_total_j"]) - idle[b] * wall) / steps
        acc.setdefault(r["item"], {}).setdefault(b, []).append((e, wall / steps, gross))
    out: dict[str, dict[int, dict[str, float]]] = {}
    for cell, blocks in acc.items():
        out[cell] = {}
        for b, vals in blocks.items():
            es = [v[0] for v in vals if v[0] is not None]
            out[cell][b] = {"net_j": float(np.mean(es)) if es else None, "s": float(np.mean([v[1] for v in vals])),
                            "gross_j": float(np.mean([v[2] for v in vals])) if es else None,
                            "idle_w": idle.get(b)}
    return out


def measured_differences(cells: dict, comps: list[dict[str, Any]], level: float) -> dict[str, Any]:
    out = {}
    for c in comps:
        a, s = cells[c["cell"]], cells[c["baseline"]]
        blocks = sorted(set(a) & set(s))
        de = np.array([a[b]["net_j"] - s[b]["net_j"] for b in blocks]) if a[blocks[0]]["net_j"] is not None else None
        dt = np.array([a[b]["s"] - s[b]["s"] for b in blocks])
        store_e = np.array([s[b]["net_j"] for b in blocks]) if de is not None else None
        rec: dict[str, Any] = {"blocks": blocks}
        tm, tl, th = t_interval(dt, level)
        rec["dt_s"] = {"value": tm, "ci_low": tl, "ci_high": th, "per_block": dt.tolist()}
        rec["store_s"] = float(np.mean([s[b]["s"] for b in blocks]))
        if de is not None:
            m, lo, hi = t_interval(de, level)
            rec["de_j"] = {"value": m, "ci_low": lo, "ci_high": hi, "per_block": de.tolist(), "sign": sign_of(lo, hi)}
            rel = de / store_e
            rm, rl, rh = t_interval(rel, level)
            rec["rel"] = {"value": rm, "ci_low": rl, "ci_high": rh, "per_block": rel.tolist()}
            rec["store_j"] = float(store_e.mean())
            rec["cell_j"] = float(np.mean([a[b]["net_j"] for b in blocks]))
        out[c["id"]] = rec
    return out


def _value(pred_entry: dict[str, Any]) -> EnergyValue:
    e = pred_entry["energy_difference"]
    return EnergyValue(e["value"], e["ci_low"], e["ci_high"], "PREDICTED", source=e.get("source", ""))


def evaluate(pred_by_id: dict[str, dict[str, Any]], measured: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    comps, err = [], []
    for i in ids:
        p = _value(pred_by_id[i])
        m = measured[i].get("de_j")
        mv = EnergyValue(m["value"], m["ci_low"], m["ci_high"], "MEASURED") if m else EnergyValue(None, None, None, "MISSING")
        if mv.kind == "MISSING":
            comps.append(Comparison(i, p.sign(), None, "UNTESTED", p.value, None))
            continue
        ps, ms = p.sign(), mv.sign()
        status = "MEASURED_AMBIGUOUS" if ms == 0 else "PREDICTED_AMBIGUOUS" if ps == 0 else ("AGREE" if ps == ms else "DISAGREE")
        comps.append(Comparison(i, ps, ms, status, p.value, mv.value))
        err.append(p.value - mv.value)
    acc = sign_accuracy(comps)
    e = np.array(err)
    acc["mae_j"] = float(np.abs(e).mean()) if len(e) else None
    acc["rmse_j"] = float(np.sqrt((e ** 2).mean())) if len(e) else None
    acc["errors_j"] = e.tolist()
    acc["rows"] = [c.__dict__ for c in comps]
    return acc


def gai001_predictions(preds: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    """Exploratory: the GAI-001 ledger (E = cF F + cB B + cT T + c1 per step) from an INVALID session, applied with the
    analytic dF, the logical dB and the time difference predicted by this session's calibrated time model."""
    # the coefficients and status are copied, unchanged, into inputs/ so that this repository runs on its own
    m = json.loads((EXPERIMENT_ROOT / "inputs" / "companion_ledger.json").read_text(encoding="utf-8"))
    co = m["ledger_coeffs"]
    tm = preds["time_model"]
    out = {}
    for i in ids:
        d = preds["deltas"][i]
        dt = float(np.dot(tm["coef"], [d[f] for f in tm["features"]]))
        v = co["F"] * d["flops"] + co["B"] * d["b_logical"] + co["T"] * dt
        out[i] = {"energy_difference": {"value": v, "ci_low": v, "ci_high": v, "kind": "PREDICTED",
                                        "source": "gai001_ledger"}}
    return {"predictions": out, "coefficients": co, "status": m["status"],
            "provenance": "GAI-001 session INVALID_SESSION (reference kernel CV above 0.10); same CPU model and thread "
                          "count; no interval available, so every prediction is treated as decisive"}


def runtime_only(measured: dict[str, Any], preds: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    p = preds["net_power_w"]["value"]
    out = {}
    for i in ids:
        dt = measured[i]["dt_s"]
        out[i] = {"energy_difference": {"value": p * dt["value"], "ci_low": p * dt["ci_low"], "ci_high": p * dt["ci_high"],
                                        "kind": "ESTIMATED", "source": "net_power_x_measured_dt"}}
    return out


def oracle(measured: dict[str, Any], preds: dict[str, Any], ids: list[str], comps: list[dict[str, Any]]):
    """Reference only, never a predictor: least squares of measured dE on the cache-aware features, in sample and
    leave-one-shape-out (all configurations of a shape held out together)."""
    from scipy.optimize import nnls

    feats = ["f_mm", "f_ew", "b_logical", "b_dram", "n_kernels"]
    X = np.array([[preds["deltas"][i][f] for f in feats] for i in ids])
    y = np.array([measured[i]["de_j"]["value"] for i in ids])
    shape = np.array([next(c["shape"] for c in comps if c["id"] == i) for i in ids])
    scale = np.where(np.abs(X).max(0) > 0, np.abs(X).max(0), 1.0)

    def fit(rows):
        # unconstrained least squares: an oracle may take any sign
        c, *_ = np.linalg.lstsq(X[rows] / scale, y[rows], rcond=None)
        return c / scale
    full = fit(np.ones(len(ids), dtype=bool))
    ins = {i: {"energy_difference": {"value": float(X[k] @ full), "ci_low": float(X[k] @ full),
                                     "ci_high": float(X[k] @ full), "kind": "ESTIMATED", "source": "oracle"}}
           for k, i in enumerate(ids)}
    loso = {}
    for s in np.unique(shape):
        c = fit(shape != s)
        for k in np.flatnonzero(shape == s):
            v = float(X[k] @ c)
            loso[ids[k]] = {"energy_difference": {"value": v, "ci_low": v, "ci_high": v, "kind": "ESTIMATED",
                                                  "source": "oracle_loso"}}
    _ = nnls  # nnls is not used: the oracle is a reference fit, not a physical model
    return ins, loso, dict(zip(feats, full.tolist()))


def h3(acc: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    st = cfg["statistics"]
    n_conf = acc["configurations"]
    if acc["decisive"] < st["min_decisive_fraction"] * n_conf:
        decision = "NOT_IDENTIFIABLE"
    elif acc["agreement"] >= st["sign_threshold"]:
        decision = "SUPPORTED"
    elif acc["wilson95"][1] < st["sign_threshold"]:
        decision = "REFUTED"
    else:
        decision = "AMBIGUOUS"
    informative = acc["measured_classes_present"] == 2
    return {"decision": decision, "agreement": acc["agreement"], "wilson95": acc["wilson95"], "decisive": acc["decisive"],
            "configurations": n_conf, "balanced_accuracy": acc["balanced_accuracy"],
            "both_measured_signs_present": informative,
            "note": None if informative else "every decisive configuration has the same measured sign, so a constant "
                                             "predictor would score the same; agreement shows calibration, not discrimination"}


def h4(measured: dict[str, Any], comps: list[dict[str, Any]], cfg: dict[str, Any], rng) -> dict[str, Any]:
    """Shape effect on relative dE, per policy: a block-restricted permutation test of the between-shape variance."""
    st = cfg["statistics"]
    out = {}
    for policy in cfg["recompute_policies"]:
        cs = [c for c in comps if c["role"] == "confirmatory" and c["policy"] == policy]
        M = np.array([measured[c["id"]]["rel"]["per_block"] for c in cs])   # shapes x blocks
        def stat(A):
            return float(np.var(A.mean(axis=1)))
        obs = stat(M)
        hits = 0
        for _ in range(st["permutation"]):
            P = M.copy()
            for b in range(P.shape[1]):
                P[:, b] = rng.permutation(P[:, b])
            hits += stat(P) >= obs
        p = (hits + 1) / (st["permutation"] + 1)
        signs = {c["shape"]: measured[c["id"]]["de_j"]["sign"] for c in cs}
        out[policy] = {"p": p, "statistic": obs, "relative_by_shape": {c["shape"]: measured[c["id"]]["rel"]["value"] for c in cs},
                       "signs": signs, "opposite_signs": (1 in signs.values()) and (-1 in signs.values())}
    ps = [v["p"] for v in out.values()]
    decision = "SUPPORTED" if min(ps) < st["h4_alpha"] else "REFUTED" if min(ps) > 0.05 else "AMBIGUOUS"
    return {"decision": decision, "by_policy": out, "min_p": min(ps)}


def h5(evals: dict[str, Any], ids: list[str], rng, n_boot: int) -> dict[str, Any]:
    en = np.abs(np.array(evals["nominal"]["errors_j"]))
    ec = np.abs(np.array(evals["cache_aware"]["errors_j"]))
    diff = en.mean() - ec.mean()
    draws = []
    for _ in range(n_boot):
        k = rng.integers(0, len(en), len(en))
        draws.append(en[k].mean() - ec[k].mean())
    lo, hi = float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))
    decision = "SUPPORTED" if lo > 0 else "REFUTED" if hi < 0 else "AMBIGUOUS"
    return {"decision": decision, "mae_nominal_j": float(en.mean()), "mae_cache_aware_j": float(ec.mean()),
            "difference_j": float(diff), "ci": [lo, hi],
            "sign_agreement_nominal": evals["nominal"]["agreement"],
            "sign_agreement_cache_aware": evals["cache_aware"]["agreement"]}


def h6(measured: dict[str, Any], costs: dict[str, Any], untimed: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for s in cfg["reversible_shapes"]:
        sid = s["id"]
        store, rec = costs[f"{sid}-store"], costs[f"{sid}-reconstruct"]
        m = measured[f"{sid}-reconstruct-vs-store"]
        peak = untimed.get("os_peak", {})
        rows.append({"shape": sid, "saved_reduction": 1 - rec["saved_activation_bytes"] / store["saved_activation_bytes"],
                     "os_peak_store": peak.get(f"{sid}-store", {}).get("step_peak_increase"),
                     "os_peak_reconstruct": peak.get(f"{sid}-reconstruct", {}).get("step_peak_increase"),
                     "de_j": m["de_j"], "rel": m["rel"], "dt_s": m["dt_s"]})
    f32 = [r for r in untimed["reconstruction"] if r["dtype"] == "float32"]
    err_pos = any(r["max_abs"] > 0 for r in f32)
    mem_ok = all(r["saved_reduction"] >= 0.5 for r in rows)
    energy_up = any(r["de_j"]["sign"] == 1 for r in rows)
    energy_down_all = all(r["de_j"]["sign"] == -1 for r in rows)
    if mem_ok and energy_up and err_pos:
        decision = "SUPPORTED"
    elif (not mem_ok) or energy_down_all:
        decision = "REFUTED"
    else:
        decision = "AMBIGUOUS"
    return {"decision": decision, "shapes": rows, "float32_error_nonzero": err_pos,
            "float32_max_abs_error": max(r["max_abs"] for r in f32), "float32_max_rel_l2": max(r["rel_l2"] for r in f32),
            "float64_max_abs_error": max(r["max_abs"] for r in untimed["reconstruction"] if r["dtype"] == "float64")}


def h7(cells: dict, preds: dict[str, Any], costs: dict[str, Any], cfg: dict[str, Any], level: float) -> dict[str, Any]:
    """Measured total energy over a family's shapes: the hybrid's frozen choices against the best fixed policy that
    fits the memory budget on every shape. The oracle choice (cheapest measured feasible policy) is a reference."""
    families = {"mlp": ["store"] + list(cfg["recompute_policies"]), "rev": ["store", "block", "reconstruct"]}
    out = {}
    for key, h in preds["hybrid"].items():
        if not h["feasible"] or not h["fixed_feasible"]:
            out[key] = {**h, "status": "NO_FEASIBLE_FIXED_POLICY" if h["feasible"] else "INFEASIBLE"}
            continue
        shapes = list(h["choice"])
        blocks = sorted(cells[f"{shapes[0]}-store"].keys())

        def total(policy_by_shape):
            return np.array([sum(cells[f"{s}-{p}"][b]["net_j"] for s, p in policy_by_shape.items()) for b in blocks])

        def mean_j(s, p):
            return float(np.mean([cells[f"{s}-{p}"][b]["net_j"] for b in blocks]))
        hyb = total(h["choice"])
        fixed = {p: total({s: p for s in shapes}) for p in h["fixed_feasible"]}
        best = min(fixed, key=lambda p: fixed[p].mean())
        m, lo, hi = t_interval(hyb - fixed[best], level)
        feasible = {s: [p for p in families[h["family"]] if costs[f"{s}-{p}"]["saved_activation_bytes"] <= h["budget_bytes"]]
                    for s in shapes}
        oracle_choice = {s: min(feasible[s], key=lambda p, s=s: mean_j(s, p)) for s in shapes}
        out[key] = {**h, "best_fixed": best, "hybrid_j": float(hyb.mean()), "best_fixed_j": float(fixed[best].mean()),
                    "difference_j": m, "ci": [lo, hi], "per_block_difference_j": (hyb - fixed[best]).tolist(),
                    "identical_to_best_fixed": all(h["choice"][s] == best for s in shapes),
                    "fixed_j": {p: float(v.mean()) for p, v in fixed.items()}, "oracle_choice": oracle_choice,
                    "oracle_j": float(total(oracle_choice).mean()),
                    "status": "IMPROVES" if hi < 0 else "WORSE" if lo > 0 else "NO_DIFFERENCE"}
    primary = [v for k, v in out.items() if k.endswith("|nominal") and "difference_j" in v]
    if any(v["status"] == "IMPROVES" for v in primary):
        decision = "SUPPORTED"
    elif primary and all(v["status"] == "WORSE" for v in primary):
        decision = "REFUTED"
    else:
        decision = "AMBIGUOUS" if primary else "UNTESTED"
    return {"decision": decision, "cases": out}


def analyze(folder: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    folder = Path(folder)
    rows = read_windows(folder)
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    preds = json.loads((folder / "predictions.json").read_text(encoding="utf-8"))
    costs = json.loads((folder / "costs.json").read_text(encoding="utf-8"))
    untimed = json.loads((folder / "untimed.json").read_text(encoding="utf-8")) if (folder / "untimed.json").exists() else {}
    calib = json.loads((folder / "calibration_rows.json").read_text(encoding="utf-8"))
    level = cfg["statistics"]["sign_interval"]
    rng = np.random.default_rng(cfg["statistics"]["seed"])
    quality = session_quality(rows, cfg)
    res: dict[str, Any] = {"session": session, "quality": quality, "costs": costs, "untimed": untimed,
                           "calibration_rows": calib, "predictions": preds, "cfg": cfg}
    cells = cell_values(rows)
    res["cells"] = cells
    res["reference"] = [{"phase": r["phase"], "block": int(r["block"]), "j_per_call": float(r["energy_total_j"]) / int(r["calls"])}
                        for r in rows if r["item"] == "reference" and r["energy_total_j"] != ""]
    from .cells import comparisons

    comps = comparisons(cfg)
    res["comparisons"] = comps
    measured = measured_differences(cells, comps, level)
    res["measured"] = measured
    if not quality["measured"] or preds.get("status") == "UNTESTED":
        res["hypotheses"] = {h: {"decision": "UNTESTED", "reason": "no measured energy"} for h in ("H3", "H4", "H5", "H6", "H7")}
        return res
    conf_ids = [c["id"] for c in comps if c["role"] == "confirmatory"]
    rev_ids = [c["id"] for c in comps if c["role"] == "reversible"]
    evals = {name: evaluate(preds["models"][name], measured, conf_ids) for name in MODEL_ORDER if name in preds["models"]}
    g1 = gai001_predictions(preds, conf_ids)
    evals["gai001_ledger"] = evaluate(g1["predictions"], measured, conf_ids)
    rt = runtime_only(measured, preds, conf_ids)
    evals["runtime_only"] = evaluate(rt, measured, conf_ids)
    ins, loso, oracle_coef = oracle(measured, preds, conf_ids, comps)
    evals["oracle_in_sample"] = evaluate(ins, measured, conf_ids)
    evals["oracle_loso"] = evaluate(loso, measured, conf_ids)
    res["evaluations"] = evals
    res["reversible_evaluations"] = {name: evaluate(preds["models"][name], measured, rev_ids)
                                     for name in MODEL_ORDER if name in preds["models"]}
    res["gai001"] = {k: v for k, v in g1.items() if k != "predictions"}
    res["oracle_coefficients"] = oracle_coef
    res["crossover"] = {"rho_star": preds["crossover_rho_star"],
                        "workload_ratio": {i: preds["models"]["nominal"][i]["workload_ratio"] for i in conf_ids + rev_ids}}
    hyp = {"H3": h3(evals[PRIMARY], cfg), "H4": h4(measured, comps, cfg, rng),
           "H5": h5(evals, conf_ids, rng, cfg["statistics"]["bootstrap"]), "H6": h6(measured, costs, untimed, cfg),
           "H7": h7(cells, preds, costs, cfg, level)}
    if not quality["valid"]:
        for v in hyp.values():
            v["decision_if_valid"] = v["decision"]
            v["decision"] = "UNTESTED"
            v["reason"] = "INVALID_SESSION: " + "; ".join(quality["reasons"])
    res["hypotheses"] = hyp
    return res
