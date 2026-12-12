"""Replication analysis of one session folder (preregistration, Sections 6 and 7; task T2).

The confirmatory decisions are computed by the original package (``reversecross.analysis.analyze``), unchanged.
This module re-expresses them as the six protocol labels and adds what the replication protocol adds:

* the config-diff guard (the session's recorded configuration must equal the frozen config.yaml);
* the leakage check (predictions hashed before the first confirmatory window, digest unchanged);
* H5 EQUIVALENT WITHIN BOUNDS with delta = 0.05 (D1) and the H4/H6/H7 identifiability conditions;
* exploratory X3 (selective equivalence), sensitivity checks R1 to R5, the Bonferroni multiplicity sensitivity
  over H4 to H7 (D2) and the per-block reference-kernel CV (diagnostic).

    python -m replication.replication_analysis --session results/replication/attempt-1
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import labels as L
from ._paths import EXPERIMENT_ROOT, REPLICATION_ROOT

from reversecross.analysis import (PRIMARY, analyze, evaluate, h3, h4, h7, measured_differences,  # noqa: E402
                                   read_windows, session_quality, t_interval)
from reversecross.cells import comparisons  # noqa: E402

HYPOTHESES = ("H3", "H4", "H5", "H6", "H7")


# ----------------------------------------------------------------------------------------------- configuration
def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def frozen_config() -> dict[str, Any]:
    """The original, unchanged session configuration."""
    return load_yaml(EXPERIMENT_ROOT / "config.yaml")


def replication_config() -> dict[str, Any]:
    return load_yaml(REPLICATION_ROOT / "config.replication.yaml")


def config_diff(a: Any, b: Any, prefix: str = "") -> list[str]:
    """Paths (dotted keys) at which two nested configurations differ; empty when they are equal."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for k in sorted(set(a) | set(b), key=str):
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in a or k not in b:
                out.append(p)
            else:
                out.extend(config_diff(a[k], b[k], p))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [prefix or "<root>"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(config_diff(x, y, f"{prefix}[{i}]"))
        return out
    if isinstance(a, bool) or isinstance(b, bool):
        return [] if type(a) is type(b) and a == b else [prefix or "<root>"]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if float(a) == float(b) else [prefix or "<root>"]
    return [] if a == b else [prefix or "<root>"]


# ------------------------------------------------------------------------------------------------- leakage check
def _utc(s: str) -> datetime:
    return datetime.fromisoformat(s)


def leakage_check(folder: Path, rows: list[dict[str, Any]], session: dict[str, Any]) -> dict[str, Any]:
    """Predictions must be frozen before the first confirmatory window and keep the digest recorded at that time."""
    conf_starts = [r["started_utc"] for r in rows if r["phase"] == "confirmatory" and r.get("started_utc")]
    first = min(conf_starts, key=_utc) if conf_starts else None
    frozen = session.get("predictions_frozen_utc")
    want = session.get("predictions_sha256")
    p = Path(folder) / "predictions.json"
    # Raw bytes on purpose: the package records this digest with provenance.sha256_file (raw bytes) on the session
    # machine, so the check must hash the same way. It is session data, not a pre-freeze code digest.
    got = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    before = bool(frozen and first and _utc(frozen) <= _utc(first))
    same = bool(want and got and want == got)
    return {"predictions_frozen_utc": frozen, "first_confirmatory_window_utc": first, "frozen_before_first": before,
            "digest_recorded": want, "digest_now": got, "digest_matches": same, "ok": before and same}


# ---------------------------------------------------------------------------------------------- helper analyses
def _conf_ids(res: dict[str, Any]) -> list[str]:
    return [c["id"] for c in res["comparisons"] if c["role"] == "confirmatory"]


def h5_equivalence(res: dict[str, Any], delta: float = 0.05) -> dict[str, Any]:
    """H5 bound delta x mean |dE| (J) over C01..C24, applied to the package's 95% bootstrap interval of D."""
    ids = _conf_ids(res)
    mean_abs = float(np.mean([abs(res["measured"][i]["de_j"]["value"]) for i in ids]))
    bound = delta * mean_abs
    h = res["hypotheses"]["H5"]
    ci = h.get("ci")
    lo, hi = (ci[0], ci[1]) if ci else (None, None)
    within = ci is not None and lo <= 0.0 <= hi and -bound <= lo and hi <= bound
    return {"delta": delta, "mean_abs_de_j": mean_abs, "bound_j": bound, "ci_j": ci, "equivalent": within,
            "difference_j": h.get("difference_j")}


def x3_selective_equivalence(res: dict[str, Any], cfg: dict[str, Any], delta: float = 0.05) -> dict[str, Any]:
    """Exploratory X3: Student t 95% interval of r_c over blocks for each selective configuration, inside +-delta?"""
    out = {}
    for c in res["comparisons"]:
        if c["role"] != "confirmatory" or c["policy"] != "selective":
            continue
        rel = res["measured"][c["id"]]["rel"]
        m, lo, hi = t_interval(np.array(rel["per_block"]), cfg["statistics"]["sign_interval"])
        out[c["id"]] = {"shape": c["shape"], "rel": m, "ci": [lo, hi], "equivalent": bool(-delta <= lo and hi <= delta)}
    return out


def _h3_from(res: dict[str, Any], cfg: dict[str, Any], measured: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    acc = evaluate(res["predictions"]["models"][PRIMARY], measured, ids)
    out = h3(acc, cfg)
    out["protocol_label"] = L.PACKAGE_TO_PROTOCOL[out["decision"]]
    return out


def r1_sign_level(res: dict[str, Any], cfg: dict[str, Any], level: float = 0.99) -> dict[str, Any]:
    """R1: measured signs from 99% Student t intervals, then the H3 rule."""
    measured = measured_differences(res["cells"], res["comparisons"], level)
    return {"level": level, **_h3_from(res, cfg, measured, _conf_ids(res))}


def r2_without_selective(res: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """R2: the H3 rule over the 18 non-selective configurations (identifiable with at least 11 decisive)."""
    ids = [c["id"] for c in res["comparisons"] if c["role"] == "confirmatory" and c["policy"] != "selective"]
    return {"configurations": len(ids), **_h3_from(res, cfg, res["measured"], ids)}


def r3_leave_one_block_out(res: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """R3: the H3 rule recomputed once per left-out block (7 blocks, 6 degrees of freedom)."""
    blocks = sorted({b for v in res["cells"].values() for b in v})
    out = []
    for drop in blocks:
        cells = {k: {b: x for b, x in v.items() if b != drop} for k, v in res["cells"].items()}
        measured = measured_differences(cells, res["comparisons"], cfg["statistics"]["sign_interval"])
        r = _h3_from(res, cfg, measured, _conf_ids(res))
        out.append({"left_out_block": drop, "decision": r["decision"], "protocol_label": r["protocol_label"],
                    "agreement": r["agreement"], "decisive": r["decisive"]})
    return out


def r4_baselines(res: dict[str, Any]) -> dict[str, Any]:
    """R4 / X1: agreement, Wilson 95% interval, balanced accuracy and MAE (J) of every model and baseline."""
    return {name: {"agreement": ev["agreement"], "wilson95": ev["wilson95"], "decisive": ev["decisive"],
                   "balanced_accuracy": ev["balanced_accuracy"], "mae_j": ev["mae_j"]}
            for name, ev in res["evaluations"].items()}


def r5_rho_overlap(res: dict[str, Any], original: tuple[float, float] = (0.148, 0.166)) -> dict[str, Any]:
    """R5 / X2: does the replication's 95% bootstrap interval of rho* (bytes/FLOP) overlap the original one?"""
    point, lo, hi = res["crossover"]["rho_star"]
    return {"rho_star": point, "ci": [lo, hi], "original_ci": list(original),
            "overlaps": bool(lo <= original[1] and original[0] <= hi)}


def multiplicity_sensitivity(res: dict[str, Any], cfg: dict[str, Any], m: int = 4) -> dict[str, Any]:
    """D2: Bonferroni over the four secondary hypotheses. H4 at 0.0125/4 per policy; H5 with a 98.75% percentile
    interval from the same 10,000 bootstrap resamples (the statistics generator is replayed through H4's
    permutations first, exactly as in ``analyze``); H7 with 98.75% Student t intervals. H6 is not adjusted."""
    st = cfg["statistics"]
    level = 1 - 0.05 / m
    rng = np.random.default_rng(st["seed"])
    h4r = h4(res["measured"], res["comparisons"], cfg, rng)        # advances the generator as analyze does
    ps = [v["p"] for v in h4r["by_policy"].values()]
    ev = res["evaluations"]
    en = np.abs(np.array(ev["nominal"]["errors_j"]))
    ec = np.abs(np.array(ev["cache_aware"]["errors_j"]))
    draws = []
    for _ in range(st["bootstrap"]):
        k = rng.integers(0, len(en), len(en))
        draws.append(en[k].mean() - ec[k].mean())
    q = (1 - level) / 2
    ci5 = [float(np.quantile(draws, q)), float(np.quantile(draws, 1 - q))]
    replay95 = [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]
    h7r = h7(res["cells"], res["predictions"], res["costs"], cfg, level)
    st7 = [v["status"] for k, v in h7r["cases"].items() if k.endswith("|nominal") and "difference_j" in v]
    return {"level": level,
            "H4": {"alpha": st["h4_alpha"] / m, "p": ps,
                   "label": L.h4_label(valid=True, p_values=ps, complete=True, alpha=st["h4_alpha"] / m)},
            "H5": {"ci": ci5, "label": L.h5_label(valid=True, ci=(ci5[0], ci5[1]), bound=None),
                   "replayed_95_ci_matches_analyze": bool(np.allclose(replay95, res["hypotheses"]["H5"]["ci"]))},
            "H7": {"statuses": st7, "label": L.h7_label(valid=True, statuses=st7)}}


def per_block_reference_cv(res: dict[str, Any]) -> dict[str, dict[int, float]]:
    """Diagnostic only: the reference kernel's CV of energy per call within each block."""
    acc: dict[str, dict[int, list[float]]] = {}
    for r in res["reference"]:
        acc.setdefault(r["phase"], {}).setdefault(int(r["block"]), []).append(r["j_per_call"])
    return {ph: {b: (float(np.std(v, ddof=1) / np.mean(v)) if len(v) > 1 else math.nan) for b, v in d.items()}
            for ph, d in acc.items()}


# ---------------------------------------------------------------------------------------------- protocol labels
def _h4_complete(res: dict[str, Any], cfg: dict[str, Any]) -> bool:
    for policy in cfg["recompute_policies"]:
        cs = [c for c in res["comparisons"] if c["role"] == "confirmatory" and c["policy"] == policy]
        ok = [c for c in cs if len(res["measured"].get(c["id"], {}).get("blocks", [])) >= 2]
        if len(ok) < len(cfg["mlp_shapes"]):
            return False
    return True


def protocol_labels(res: dict[str, Any], cfg: dict[str, Any], leak_ok: bool, delta: float) -> dict[str, Any]:
    """The six-label outcome of every hypothesis for one attempt."""
    hyp = res["hypotheses"]
    valid = bool(res["quality"]["valid"])
    if "by_policy" not in hyp["H4"]:
        # no measured energy at all: nothing can be decided
        return {"labels": {h: L.INV for h in HYPOTHESES}, "package_decisions": {h: hyp[h]["decision"] for h in hyp},
                "consistent_with_package": {}}
    # an invalid session: the package writes UNTESTED and keeps the decision it would have made
    def dec(h: str) -> dict[str, Any]:
        v = dict(hyp[h])
        if "decision_if_valid" in v:
            v["decision"] = v["decision_if_valid"]
        return v
    out: dict[str, Any] = {}
    a = dec("H3")
    out["H3"] = L.h3_label(valid=valid, decisive=a["decisive"], configurations=a["configurations"],
                           agreement=a["agreement"], wilson_upper=a["wilson95"][1] if a["wilson95"] else None,
                           predictions_ok=leak_ok, threshold=cfg["statistics"]["sign_threshold"],
                           min_decisive_fraction=cfg["statistics"]["min_decisive_fraction"])
    b = dec("H4")
    out["H4"] = L.h4_label(valid=valid, p_values=[v["p"] for v in b["by_policy"].values()],
                           complete=_h4_complete(res, cfg), alpha=cfg["statistics"]["h4_alpha"])
    c = dec("H5")
    eq = h5_equivalence(res, delta)
    out["H5"] = L.ordered_label(L.Conditions(invalid=not valid, not_identifiable=not leak_ok)) \
        if not leak_ok or not valid else L.h5_label(valid=valid, ci=tuple(c["ci"]), bound=eq["bound_j"])
    d = dec("H6")
    out["H6"] = L.h6_label(valid=valid, available=True, reductions=[r["saved_reduction"] for r in d["shapes"]],
                           energy_signs=[r["de_j"]["sign"] for r in d["shapes"]],
                           float32_error_nonzero=d["float32_error_nonzero"])
    e = dec("H7")
    st7 = [v["status"] for k, v in e["cases"].items() if k.endswith("|nominal") and "difference_j" in v]
    out["H7"] = L.h7_label(valid=valid, statuses=st7, predictions_ok=leak_ok)
    # consistency with the package's own decisions where the rules coincide
    pkg = {h: L.PACKAGE_TO_PROTOCOL.get(dec(h)["decision"], dec(h)["decision"]) for h in HYPOTHESES}
    agree = {}
    if valid and leak_ok:
        agree = {"H3": pkg["H3"] == out["H3"], "H4": pkg["H4"] == out["H4"] or out["H4"] == L.NID,
                 "H5": pkg["H5"] == out["H5"] or (out["H5"] == L.EQV and pkg["H5"] == L.INC),
                 "H6": pkg["H6"] == out["H6"], "H7": pkg["H7"] == out["H7"] or out["H7"] == L.NID}
    return {"labels": out, "package_decisions": pkg, "consistent_with_package": agree}


# ----------------------------------------------------------------------------------------------------- driver
def run(folder: Path, cfg: dict[str, Any] | None = None, rcfg: dict[str, Any] | None = None,
        with_sensitivity: bool = True) -> dict[str, Any]:
    """Analyse one attempt folder. Refuses (status REFUSED_CONFIG_DIFF) if the session ran another configuration."""
    folder = Path(folder)
    cfg = frozen_config() if cfg is None else cfg
    rcfg = replication_config() if rcfg is None else rcfg
    delta = float(rcfg["analysis"]["delta"])
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    diff = config_diff(session.get("config", {}), cfg)
    if diff:
        return {"status": "REFUSED_CONFIG_DIFF", "config_diff": diff, "labels": None}
    rows = read_windows(folder)
    leak = leakage_check(folder, rows, session)
    res = analyze(folder, cfg)
    quality = session_quality(rows, cfg)
    lab = protocol_labels(res, cfg, leak["ok"], delta)
    out: dict[str, Any] = {"status": "ANALYSED", "session_valid": bool(quality["valid"]),
                           "quality_reasons": quality["reasons"], "leakage": leak, **lab}
    h3r = res["hypotheses"]["H3"]
    out["H3_detail"] = {k: h3r.get(k) for k in ("agreement", "wilson95", "decisive", "configurations",
                                                 "balanced_accuracy", "both_measured_signs_present", "note")}
    out["H5_equivalence"] = h5_equivalence(res, delta)
    out["X3_selective_equivalence"] = x3_selective_equivalence(res, cfg, delta)
    out["per_block_reference_cv"] = per_block_reference_cv(res)
    if with_sensitivity and quality["valid"] and leak["ok"]:
        a = rcfg["analysis"]
        out["R1"] = r1_sign_level(res, cfg, float(a["sign_level_r1"]))
        out["R2"] = r2_without_selective(res, cfg)
        out["R3"] = r3_leave_one_block_out(res, cfg)
        out["R4"] = r4_baselines(res)
        out["R5"] = r5_rho_overlap(res, tuple(a["original_rho_interval"]))
        out["multiplicity_sensitivity"] = multiplicity_sensitivity(res, cfg, int(a["multiplicity_secondary"]))
    return out


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def write(result: dict[str, Any], path: Path) -> None:
    Path(path).write_text(json.dumps(_jsonable(copy.deepcopy(result)), indent=1), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="replication.replication_analysis")
    ap.add_argument("--session", required=True)
    args = ap.parse_args(argv)
    folder = Path(args.session)
    if not folder.is_absolute():
        folder = EXPERIMENT_ROOT / folder
    result = run(folder)
    write(result, folder / "replication_analysis.json")
    print(json.dumps(_jsonable({"status": result["status"], "labels": result.get("labels")}), indent=1))
    return 0 if result["status"] == "ANALYSED" else 1


if __name__ == "__main__":
    sys.exit(main())
