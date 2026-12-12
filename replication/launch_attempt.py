"""Attempt launcher: gates G1, G2 and the attempt rule (preregistration, Section 7; task T1).

    python -m replication.launch_attempt            # one attempt, if the rule allows one

Order: G1 code gate (run from the public repository, seven digests and the PyTorch build; a failure blocks the
launch and is not an attempt); the attempt rule (at most three attempts; a new one only after a refusal by G3 to G6; none after a valid one);
G2 quiet-machine gate and 120 s cooldown (waits, never refuses); then the original commands, unchanged:

    python -m reversecross.cli session --config config.yaml --out <attempt folder>
    python -m reversecross.cli analyze --config config.yaml --session <attempt folder>

The attempt is then classified: G3 (sensor refused before any window), G6 (crash, missing file or missing block),
G4 (reference CV above 0.10 in either phase), G5 (median foreign load above 10 cores), or VALID. Every attempt is
appended to attempts.json with its times, gate values and verdict.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from . import hashing
from ._paths import EXPERIMENT_ROOT
from .replication_analysis import frozen_config, replication_config, run as replication_run, write

SENSOR_REFUSAL_TEXT = "direct CPU energy is required but unavailable"


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ------------------------------------------------------------------------------------------------ gate G1
def check_torch_build(required: str = "2.14.0+cu130", found: str | None = None) -> dict[str, Any]:
    """G1, software part: torch.__version__ must equal the recorded build string exactly."""
    if found is None:
        import torch
        found = torch.__version__
    return {"required": required, "found": found, "ok": found == required}


def code_gate(required_torch: str, torch_found: str | None = None, layout: str | None = None) -> dict[str, Any]:
    """G1: the run location, the seven pre-freeze digests and the PyTorch build. ``ok`` False blocks the launch
    (not an attempt). Outside the public repository the gate always refuses: run from the public repository."""
    layout = hashing.LAYOUT if layout is None else layout
    refusal = hashing.layout_refusal(layout)
    mism = hashing.verify_digests()
    tb = check_torch_build(required_torch, torch_found)
    return {"layout": layout, "layout_refusal": refusal, "digest_mismatches": mism, "torch": tb,
            "ok": refusal is None and not mism and tb["ok"]}


# ------------------------------------------------------------------------------------------------ gate G2
@dataclass
class QuietResult:
    quiet: bool
    waited_s: float
    cpu_percent_at_start: float | None
    browsers_seen: list[str]


def _process_names() -> list[str]:
    import psutil
    names = []
    for p in psutil.process_iter(["name"]):
        try:
            names.append((p.info.get("name") or "").lower())
        except Exception:  # process ended while listing
            continue
    return names


def _cpu_percent(seconds: float) -> float:
    import psutil
    return float(psutil.cpu_percent(interval=seconds))


def wait_for_quiet(browsers: Iterable[str] = ("chrome.exe", "msedge.exe", "firefox.exe"), cpu_percent: float = 15.0,
                   sample_s: float = 10.0, poll_s: float = 20.0, cooldown_s: float = 120.0,
                   max_wait_s: float = 43200.0, *, names: Callable[[], list[str]] = _process_names,
                   cpu: Callable[[float], float] = _cpu_percent, sleep: Callable[[float], None] = time.sleep,
                   clock: Callable[[], float] = time.monotonic) -> QuietResult:
    """G2, the E2AGI GAI-007 rule: wait until no browser process runs and system CPU use over ``sample_s`` is below
    ``cpu_percent``, polling every ``poll_s``; then idle ``cooldown_s``. If the machine is not quiet within
    ``max_wait_s``, return quiet=False: no attempt starts and none is counted."""
    wanted = {b.lower() for b in browsers}
    t0 = clock()
    seen: set[str] = set()
    while True:
        running = sorted(wanted.intersection(names()))
        seen.update(running)
        load = None if running else cpu(sample_s)
        if not running and load is not None and load < cpu_percent:
            sleep(cooldown_s)
            return QuietResult(True, clock() - t0, load, sorted(seen))
        if clock() - t0 >= max_wait_s:
            return QuietResult(False, clock() - t0, load, sorted(seen))
        sleep(poll_s)


# ---------------------------------------------------------------------------------------------- attempt rule
def load_attempts(path: Path) -> list[dict[str, Any]]:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def next_attempt(records: list[dict[str, Any]], max_attempts: int = 3,
                 refusing_gates: Iterable[str] = ("G3", "G4", "G5", "G6")) -> dict[str, Any]:
    """The attempt rule. Returns {"attempt": k} when attempt k (1-based) may start, else {"attempt": None, ...}
    with the reason: a valid attempt exists (it is the confirmatory one), the cap is reached (every hypothesis is
    INVALID EXPERIMENT), or an earlier attempt has no refusing gate recorded (the rule cannot be applied)."""
    gates = set(refusing_gates)
    for r in records:
        if r.get("verdict") == "VALID":
            return {"attempt": None, "reason": "a valid attempt exists", "confirmatory_attempt": r["attempt"]}
    for r in records:
        if r.get("verdict") != "REFUSED" or r.get("gate") not in gates:
            return {"attempt": None, "reason": f"attempt {r.get('attempt')} has no refusing gate recorded"}
    if len(records) >= max_attempts:
        return {"attempt": None, "reason": "attempt cap reached; every hypothesis is INVALID EXPERIMENT",
                "study_invalid": True}
    return {"attempt": len(records) + 1}


def study_outcome(records: list[dict[str, Any]], max_attempts: int = 3) -> dict[str, Any]:
    """Which attempt is confirmatory, or whether the study is INVALID EXPERIMENT, or still open."""
    for r in records:
        if r.get("verdict") == "VALID":
            return {"status": "CONFIRMATORY_ATTEMPT", "attempt": r["attempt"]}
    if len(records) >= max_attempts:
        return {"status": "INVALID_EXPERIMENT", "attempt": None}
    return {"status": "OPEN", "attempt": None}


# ----------------------------------------------------------------------------------------- classification
def _window_rows(folder: Path) -> list[dict[str, Any]] | None:
    for name, opener in (("windows.csv.gz", gzip.open), ("windows.csv", open)):
        p = folder / name
        if p.exists():
            with opener(p, "rt", newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
    return None


def completeness(folder: Path, cfg: dict[str, Any], rcfg: dict[str, Any]) -> dict[str, Any]:
    """G6: every calibration and confirmatory block finished, and the required files exist."""
    comp = rcfg["completeness"]
    missing = [f for f in comp["required_files"] if not (folder / f).exists()]
    rows = _window_rows(folder) or []
    n_cells = len(cfg["mlp_shapes"]) * (1 + len(cfg["recompute_policies"])) + 3 * len(cfg["reversible_shapes"])
    per_block_conf = n_cells * cfg["measurement"]["windows_per_cell"]
    per_block_cal = 10 * cfg["measurement"]["windows_per_cell"]   # ten calibration microbenchmarks
    count: dict[tuple[str, int], int] = {}
    for r in rows:
        if r["item"] in ("idle", "reference"):
            continue
        key = (r["phase"], int(r["block"]))
        count[key] = count.get(key, 0) + 1
    cal = sum(1 for (ph, _), n in count.items() if ph == "calibration" and n == per_block_cal)
    conf = sum(1 for (ph, _), n in count.items() if ph == "confirmatory" and n == per_block_conf)
    ok = not missing and cal >= comp["calibration_blocks"] and conf >= comp["confirmatory_blocks"]
    return {"missing_files": missing, "calibration_blocks": cal, "confirmatory_blocks": conf, "ok": ok}


def classify_attempt(folder: Path, returncode: int, cfg: dict[str, Any], rcfg: dict[str, Any],
                     log_text: str = "") -> dict[str, Any]:
    """Gate order G3, G6, G4, G5. G3: the session exited before any window, refused by the sensor validation.
    G6: crash, stop, missing file or missing block. G4/G5: judged on the complete record by the package's own
    session_quality."""
    from reversecross.analysis import session_quality

    folder = Path(folder)
    rows = _window_rows(folder)
    if returncode != 0 and not rows and SENSOR_REFUSAL_TEXT in log_text:
        return {"verdict": "REFUSED", "gate": "G3", "detail": "sensor validation refused before any window"}
    comp = completeness(folder, cfg, rcfg)
    if returncode != 0 or not comp["ok"]:
        return {"verdict": "REFUSED", "gate": "G6", "detail": {"returncode": returncode, **comp}}
    q = session_quality(rows, cfg)
    values = {"reference_cv": {ph: q[ph]["reference_cv"] for ph in ("calibration", "confirmatory")},
              "median_foreign_cores": q["median_foreign_cores"], "measured": q["measured"]}
    lim = cfg["stability"]
    cvs = [v for v in values["reference_cv"].values()]
    if not q["measured"] or any(v is None or v > lim["max_reference_cv"] for v in cvs):
        return {"verdict": "REFUSED", "gate": "G4", "detail": values}
    if q["median_foreign_cores"] is None or q["median_foreign_cores"] > lim["max_median_foreign_cores"]:
        return {"verdict": "REFUSED", "gate": "G5", "detail": values}
    return {"verdict": "VALID", "gate": None, "detail": values}


# ---------------------------------------------------------------------------------------------- one attempt
def run_attempt(k: int, rcfg: dict[str, Any], quiet: QuietResult, python: str = sys.executable) -> dict[str, Any]:
    """Run the original session and analysis commands for attempt k and classify the result."""
    cfg = frozen_config()
    out = EXPERIMENT_ROOT / rcfg["results_dir"] / f"attempt-{k}"
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} is not empty: an attempt folder is never reused")
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    rec: dict[str, Any] = {"attempt": k, "folder": str(out.relative_to(EXPERIMENT_ROOT).as_posix()),
                           "quiet_gate": quiet.__dict__, "started_utc": now_utc()}
    cmd = [python, "-m", "reversecross.cli", "session", "--config", rcfg["session_config"], "--out", str(out)]
    proc = subprocess.run(cmd, cwd=EXPERIMENT_ROOT / "src", env=env, capture_output=True, text=True)
    rec["session_returncode"] = proc.returncode
    log_text = proc.stdout + proc.stderr
    (out / "launcher_stdout.txt").write_text(log_text, encoding="utf-8")
    rec.update(classify_attempt(out, proc.returncode, cfg, rcfg, log_text))
    if proc.returncode == 0:
        a = subprocess.run([python, "-m", "reversecross.cli", "analyze", "--config", rcfg["session_config"],
                            "--session", str(out)], cwd=EXPERIMENT_ROOT / "src", env=env, capture_output=True,
                           text=True)
        rec["analyze_returncode"] = a.returncode
    rec["finished_utc"] = now_utc()
    if rec["verdict"] == "VALID":
        write(replication_run(out, cfg, rcfg), out / "replication_analysis.json")
    return rec


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(prog="replication.launch_attempt").parse_args(argv)
    rcfg = replication_config()
    log_path = EXPERIMENT_ROOT / rcfg["results_dir"] / "attempts.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    gate = code_gate(rcfg["code_gate"]["torch_version"])
    if not gate["ok"]:
        blocked = log_path.parent / "blocked_launches.json"
        prev = load_attempts(blocked)
        prev.append({"time_utc": now_utc(), **gate})
        blocked.write_text(json.dumps(prev, indent=1), encoding="utf-8")
        if gate["layout_refusal"]:
            print("G1 failed:", gate["layout_refusal"])
        print("G1 failed: launch blocked, no attempt counted", json.dumps(gate, indent=1))
        return 2
    records = load_attempts(log_path)
    nxt = next_attempt(records, rcfg["attempts"]["max_attempts"], rcfg["attempts"]["refusing_gates"])
    if nxt["attempt"] is None:
        print(json.dumps({**nxt, **study_outcome(records, rcfg["attempts"]["max_attempts"])}, indent=1))
        return 0
    q = rcfg["quiet_gate"]
    quiet = wait_for_quiet(q["browser_processes"], q["cpu_percent_below"], q["sample_seconds"], q["poll_seconds"],
                           q["cooldown_seconds"], q["max_wait_seconds"])
    if not quiet.quiet:
        print("G2: the machine did not become quiet; no attempt started and none counted")
        return 3
    rec = run_attempt(nxt["attempt"], rcfg, quiet)
    records.append(rec)
    log_path.write_text(json.dumps(records, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("attempt", "verdict", "gate")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
