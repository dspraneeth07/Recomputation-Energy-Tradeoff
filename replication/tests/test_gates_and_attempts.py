"""Attempt cap, quiet-machine gate, code gate, config-diff guard, leakage check and attempt classification."""
import csv
import gzip
import hashlib
import json

import pytest

from replication import _paths, hashing
from replication.launch_attempt import (SENSOR_REFUSAL_TEXT, check_torch_build, classify_attempt, code_gate,
                                        completeness, next_attempt, study_outcome, wait_for_quiet)
from replication.replication_analysis import config_diff, frozen_config, leakage_check, replication_config


def R(k, g):
    return {"attempt": k, "verdict": "REFUSED", "gate": g}


def V(k):
    return {"attempt": k, "verdict": "VALID", "gate": None}


# ---------------------------------------------------------------------------------------------- attempt rule
@pytest.mark.parametrize("records, expected", [
    ([], 1), ([R(1, "G4")], 2), ([R(1, "G3"), R(2, "G6")], 3), ([R(1, "G3"), R(2, "G6"), R(3, "G5")], None),
    ([V(1)], None), ([R(1, "G4"), V(2)], None), ([R(1, "G4"), V(2), R(3, "G4")], None),
    ([{"attempt": 1, "verdict": "REFUSED", "gate": None}], None),
    ([{"attempt": 1, "verdict": "REFUSED", "gate": "G1"}], None),
])
def test_attempt_cap_and_refusal_rule(records, expected):
    assert next_attempt(records, 3)["attempt"] == expected


def test_three_refusals_make_the_study_invalid():
    recs = [R(1, "G4"), R(2, "G4"), R(3, "G4")]
    assert next_attempt(recs)["study_invalid"] is True
    assert study_outcome(recs)["status"] == "INVALID_EXPERIMENT"
    assert study_outcome([R(1, "G4"), V(2)]) == {"status": "CONFIRMATORY_ATTEMPT", "attempt": 2}
    assert study_outcome([R(1, "G4")])["status"] == "OPEN"


def test_first_valid_attempt_counts_even_if_later_records_exist():
    assert study_outcome([V(1), V(2)])["attempt"] == 1


# ------------------------------------------------------------------------------------------------ quiet gate
class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_quiet_gate_waits_for_browsers_and_load_then_cools_down():
    clock = FakeClock()
    seq_names = iter([["chrome.exe", "python.exe"], ["python.exe"], ["python.exe"]])
    seq_cpu = iter([40.0, 5.0])
    res = wait_for_quiet(names=lambda: next(seq_names), cpu=lambda s: next(seq_cpu), sleep=clock.sleep, clock=clock)
    assert res.quiet and res.cpu_percent_at_start == 5.0 and res.browsers_seen == ["chrome.exe"]
    assert clock.t == pytest.approx(20 + 20 + 120)   # two polls, then the 120 s cooldown


def test_quiet_gate_gives_up_without_starting_an_attempt():
    clock = FakeClock()
    res = wait_for_quiet(names=lambda: ["msedge.exe"], cpu=lambda s: 0.0, sleep=clock.sleep, clock=clock,
                         max_wait_s=100.0)
    assert not res.quiet and clock.t >= 100.0


def test_quiet_gate_threshold_is_strict():
    clock = FakeClock()
    seq = iter([15.0, 14.9])
    res = wait_for_quiet(names=lambda: [], cpu=lambda s: next(seq), sleep=clock.sleep, clock=clock)
    assert res.quiet and res.cpu_percent_at_start == 14.9


# ------------------------------------------------------------------------------------------------- code gate
def test_torch_build_string_must_match_exactly():
    assert check_torch_build("2.14.0+cu130", "2.14.0+cu130")["ok"]
    assert not check_torch_build("2.14.0+cu130", "2.14.0+cpu")["ok"]
    assert not check_torch_build("2.14.0+cu130", "2.14.0")["ok"]


def test_directory_digest_matches_an_independent_reference(tmp_path):
    (tmp_path / "b").mkdir()
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    (tmp_path / "b" / "c.py").write_bytes(b"y = 2\n")
    (tmp_path / "B.txt").write_bytes(b"upper\n")
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"ignored")
    ref = hashlib.sha256()
    for rel in sorted(["a.py", "b/c.py", "B.txt"]):
        ref.update(rel.encode() + b"\0" + (tmp_path / rel).read_bytes() + b"\0")
    got, n = hashing.dir_digest(tmp_path)
    assert (got, n) == (ref.hexdigest(), 3)
    assert hashing.list_files(tmp_path) == ["B.txt", "a.py", "b/c.py"]   # Python string order


def test_frozen_digests_hold_and_a_change_is_caught(tmp_path):
    assert hashing.verify_digests() == []
    if hashing.LAYOUT == "public":                  # the canonical run location checks the public digests
        assert hashing.EXPECTED_DIGESTS is hashing.PUBLIC_DIGESTS
        assert hashing.verify_digests(hashing.PUBLIC_DIGESTS, hashing.PUBLIC_PATHS) == []
    else:                                           # the working copy still matches the original study's digests
        assert hashing.EXPECTED_DIGESTS is hashing.ORIGINAL_DIGESTS
    f = tmp_path / "config.yaml"
    f.write_text("blocks: 8\n")
    good = hashing.file_digest(f)
    assert hashing.verify_digests({"config.yaml": good}, {"config.yaml": f}) == []
    f.write_text("blocks: 9\n")
    bad = hashing.verify_digests({"config.yaml": good}, {"config.yaml": f})
    assert len(bad) == 1 and bad[0]["item"] == "config.yaml"
    assert hashing.verify_digests({"x": good}, {"x": tmp_path / "missing"})[0]["found"] == "MISSING"



def test_layout_is_detected_from_the_files_present(tmp_path):
    pub = tmp_path / "pub"
    (pub / "shared").mkdir(parents=True)
    (pub / "shared" / "energy_ledger.py").write_text("")
    (pub / "src" / "jouleledger").mkdir(parents=True)
    assert _paths.detect_layout(pub) == "public"
    assert _paths.layout_roots(pub, "public") == (pub, pub / "src")
    mono = tmp_path / "mono"
    exp = mono / "experiments" / "study"
    exp.mkdir(parents=True)
    (mono / "shared").mkdir()
    (mono / "shared" / "energy_ledger.py").write_text("")
    inst = mono / "experiments" / _paths.INSTRUMENT_STUDY_DIR / "src" / "jouleledger"
    inst.mkdir(parents=True)
    assert _paths.detect_layout(exp) == "monorepo"
    assert _paths.layout_roots(exp, "monorepo") == (mono, inst.parent)
    assert _paths.detect_layout(tmp_path / "empty") == "unknown"
    assert hashing.LAYOUT in ("public", "monorepo")


@pytest.mark.parametrize("layout", ["monorepo", "unknown"])
def test_code_gate_refuses_outside_the_public_repository(layout):
    gate = code_gate("2.14.0+cu130", "2.14.0+cu130", layout=layout)
    assert gate["ok"] is False
    assert "run from the public repository" in gate["layout_refusal"]
    assert _paths.PUBLIC_REPOSITORY_URL in gate["layout_refusal"]


def test_code_gate_in_this_layout():
    gate = code_gate("2.14.0+cu130", "2.14.0+cu130")
    assert gate["digest_mismatches"] == []
    if hashing.LAYOUT == "public":
        assert gate["layout_refusal"] is None and gate["ok"] is True
    else:                                            # the working copy: a real attempt is refused
        assert gate["ok"] is False and "run from the public repository" in gate["layout_refusal"]
    assert code_gate("2.14.0+cu130", "2.14.0+cpu", layout="public")["ok"] is False


def _write_tree(root, eol):
    """A small tree: text files with the given line ending and one binary file holding CR LF bytes."""
    (root / "pkg" / "sub").mkdir(parents=True)
    (root / "__pycache__").mkdir()
    texts = {"config.yaml": "blocks: 8\nseed: 1\n", "pkg/a.py": "x = 1\n\ny = 2\n", "pkg/sub/b.txt": "one\ntwo\n"}
    for rel, text in texts.items():
        (root / rel).write_bytes(text.replace("\n", eol).encode("utf-8"))
    (root / "pkg" / "blob.bin").write_bytes(b"\x00\x01\r\n\x02\r\n")
    (root / "__pycache__" / "a.pyc").write_bytes(b"ignored")


def test_digests_are_independent_of_line_endings(tmp_path):
    trees = {}
    for name, eol in (("asis", None), ("crlf", "\r\n"), ("lf", "\n")):
        trees[name] = tmp_path / name
    _write_tree(trees["asis"], "\n")
    with open(trees["asis"] / "pkg" / "c.py", "wb") as fh:          # mixed endings in the as-is copy
        fh.write(b"a = 1\r\nb = 2\n")
    for name in ("crlf", "lf"):
        eol = "\r\n" if name == "crlf" else "\n"
        _write_tree(trees[name], eol)
        (trees[name] / "pkg" / "c.py").write_bytes(("a = 1" + eol + "b = 2" + eol).encode())
    dirs = {k: hashing.dir_digest(v) for k, v in trees.items()}
    assert dirs["asis"] == dirs["crlf"] == dirs["lf"]
    assert dirs["lf"][1] == 5
    files = {k: hashing.file_digest(v / "config.yaml") for k, v in trees.items()}
    assert len(set(files.values())) == 1
    assert files["lf"] == hashlib.sha256(b"blocks: 8\nseed: 1\n").hexdigest()
    blob = trees["crlf"] / "pkg" / "blob.bin"                          # binary: hashed unchanged
    assert hashing.normalised_bytes(blob) == b"\x00\x01\r\n\x02\r\n"
    assert hashing.file_digest(blob) == hashlib.sha256(b"\x00\x01\r\n\x02\r\n").hexdigest()
    late_nul = tmp_path / "late.txt"                                   # NUL only after 8,000 bytes: still text
    late_nul.write_bytes(b"a\r\n" * 3000 + b"\x00")
    assert hashing.normalised_bytes(late_nul) == b"a\n" * 3000 + b"\x00"

# ----------------------------------------------------------------------------------------- config-diff guard
def test_config_diff_guard():
    cfg = frozen_config()
    same = json.loads(json.dumps(cfg))
    assert config_diff(same, cfg) == []
    changed = json.loads(json.dumps(cfg))
    changed["blocks"] = 7
    changed["mlp_shapes"][2]["depth"] = 5
    changed["statistics"]["new_key"] = 1
    assert config_diff(changed, cfg) == ["blocks", "mlp_shapes[2].depth", "statistics.new_key"]
    assert config_diff({"x": 1}, {"x": 1.0}) == []          # YAML and JSON may store 1 and 1.0
    assert config_diff({"x": [1, 2]}, {"x": [1]}) == ["x"]
    assert config_diff({"x": True}, {"x": 1}) == ["x"]


# ---------------------------------------------------------------------------------------------- leakage check
def _rows(times):
    return [{"phase": "confirmatory", "started_utc": t} for t in times]


def test_leakage_check(tmp_path):
    (tmp_path / "predictions.json").write_text("{}")
    sha = hashlib.sha256(b"{}").hexdigest()
    rows = _rows(["2026-12-12T01:00:00+00:00", "2026-12-12T00:30:00+00:00"])
    ok = leakage_check(tmp_path, rows, {"predictions_frozen_utc": "2026-12-12T00:29:59+00:00",
                                        "predictions_sha256": sha})
    assert ok["ok"] and ok["first_confirmatory_window_utc"] == "2026-12-12T00:30:00+00:00"
    late = leakage_check(tmp_path, rows, {"predictions_frozen_utc": "2026-12-12T00:31:00+00:00",
                                          "predictions_sha256": sha})
    assert not late["ok"]
    changed = leakage_check(tmp_path, rows, {"predictions_frozen_utc": "2026-12-12T00:00:00+00:00",
                                             "predictions_sha256": "0" * 64})
    assert not changed["ok"] and not changed["digest_matches"]


# --------------------------------------------------------------------------------------- attempt classification
FIELDS = ["phase", "block", "item", "calls", "steps", "wall_s", "foreign_cores", "energy_total_j", "started_utc"]


def _write_windows(folder, rows):
    with gzip.open(folder / "windows.csv.gz", "wt", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def _session_rows(cv_scale=0.0, foreign=0.5, conf_blocks=8):
    cfg = frozen_config()
    n_cells = 6 * 5 + 9
    rows = []
    for phase, nb, per in (("calibration", 5, 10), ("confirmatory", conf_blocks, n_cells)):
        for b in range(nb):
            rows.append({"phase": phase, "block": b, "item": "idle", "calls": 1, "steps": 0, "wall_s": 10,
                         "foreign_cores": 0.1, "energy_total_j": 150})
            for k in range(3):
                f = 1 + cv_scale * (1 if (b + k) % 2 else -1)
                rows.append({"phase": phase, "block": b, "item": "reference", "calls": 100, "steps": 0, "wall_s": 3,
                             "foreign_cores": foreign, "energy_total_j": 30 * f})
            for i in range(per):
                for w in range(cfg["measurement"]["windows_per_cell"]):
                    rows.append({"phase": phase, "block": b, "item": f"cell{i}", "calls": 10, "steps": 10,
                                 "wall_s": 5, "foreign_cores": foreign, "energy_total_j": 200})
    return rows


@pytest.mark.parametrize("kwargs, rc, gate", [
    ({}, 0, None), ({"cv_scale": 0.15}, 0, "G4"), ({"foreign": 11.0}, 0, "G5"), ({"conf_blocks": 7}, 0, "G6"),
    ({}, 1, "G6"), ({"cv_scale": 0.15, "conf_blocks": 7}, 0, "G6"),
])
def test_classification_gate_order(tmp_path, kwargs, rc, gate):
    cfg, rcfg = frozen_config(), replication_config()
    _write_windows(tmp_path, _session_rows(**kwargs))
    for f in ("predictions.json", "session.json"):
        (tmp_path / f).write_text("{}")
    got = classify_attempt(tmp_path, rc, cfg, rcfg)
    assert got["gate"] == gate and got["verdict"] == ("VALID" if gate is None else "REFUSED")


def test_sensor_refusal_is_g3_and_other_early_crash_is_g6(tmp_path):
    cfg, rcfg = frozen_config(), replication_config()
    assert classify_attempt(tmp_path, 1, cfg, rcfg, f"RuntimeError: {SENSOR_REFUSAL_TEXT}: x")["gate"] == "G3"
    assert classify_attempt(tmp_path, 1, cfg, rcfg, "MemoryError")["gate"] == "G6"


def test_completeness_counts_blocks(tmp_path):
    cfg, rcfg = frozen_config(), replication_config()
    _write_windows(tmp_path, _session_rows(conf_blocks=8))
    c = completeness(tmp_path, cfg, rcfg)
    assert c["calibration_blocks"] == 5 and c["confirmatory_blocks"] == 8
    assert c["missing_files"] == ["predictions.json", "session.json"] and not c["ok"]
