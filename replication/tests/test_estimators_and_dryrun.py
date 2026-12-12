"""New estimators against direct references computed from the raw simulated windows, and the full dry run."""
import csv
import gzip
import json
import math

import numpy as np
import pytest
from scipy import stats

from replication import labels as L
from replication import simulate_session as sim
from replication.replication_analysis import (frozen_config, h5_equivalence, replication_config, run,
                                              x3_selective_equivalence)
from reversecross.analysis import analyze


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    root = tmp_path_factory.mktemp("sim")
    cfg = frozen_config()
    base = sim.base_predictions(cfg, root / "_base")
    sc = sim.scenarios(cfg)[0]
    folder = root / sc.name
    planted = sim.make_session(folder, sc, base)
    return folder, cfg, planted


def _raw_net_per_block(folder):
    """Net J per step per (cell, block) straight from the csv: (E - P_idle * wall) / steps, mean of windows."""
    with gzip.open(folder / "windows.csv.gz", "rt", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    idle = {int(r["block"]): float(r["energy_total_j"]) / float(r["wall_s"])
            for r in rows if r["phase"] == "confirmatory" and r["item"] == "idle"}
    acc = {}
    for r in rows:
        if r["phase"] != "confirmatory" or r["item"] in ("idle", "reference"):
            continue
        b = int(r["block"])
        v = (float(r["energy_total_j"]) - idle[b] * float(r["wall_s"])) / int(r["steps"])
        acc.setdefault(r["item"], {}).setdefault(b, []).append(v)
    return {c: {b: float(np.mean(v)) for b, v in d.items()} for c, d in acc.items()}


def test_measured_differences_recover_the_planted_means(session):
    folder, cfg, planted = session
    res = analyze(folder, cfg)
    for cid, want in planted.items():
        assert res["measured"][cid]["de_j"]["value"] == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_x3_interval_matches_the_closed_form_t_interval(session):
    folder, cfg, _ = session
    res = analyze(folder, cfg)
    net = _raw_net_per_block(folder)
    x3 = x3_selective_equivalence(res, cfg, 0.05)
    assert len(x3) == 6
    for cid, v in x3.items():
        shape = v["shape"]
        r = np.array([(net[f"{shape}-selective"][b] - net[f"{shape}-store"][b]) / net[f"{shape}-store"][b]
                      for b in range(8)])
        half = stats.t.ppf(0.975, 7) * r.std(ddof=1) / math.sqrt(8)
        assert v["ci"] == pytest.approx([r.mean() - half, r.mean() + half], rel=1e-9, abs=1e-12)
        assert v["equivalent"] == bool(-0.05 <= r.mean() - half and r.mean() + half <= 0.05)


def test_h5_bound_is_delta_times_mean_absolute_difference(session):
    folder, cfg, planted = session
    res = analyze(folder, cfg)
    eq = h5_equivalence(res, 0.05)
    conf = [c["id"] for c in res["comparisons"] if c["role"] == "confirmatory"]
    assert eq["bound_j"] == pytest.approx(0.05 * np.mean([abs(planted[i]) for i in conf]), rel=1e-9)
    assert eq["ci_j"] == res["hypotheses"]["H5"]["ci"]


def test_h5_bootstrap_is_reproduced_from_a_dense_reference(session):
    """The package's H5 interval equals a direct re-implementation that replays the statistics generator."""
    folder, cfg, _ = session
    res = analyze(folder, cfg)
    out = run(folder, cfg, replication_config())
    assert out["multiplicity_sensitivity"]["H5"]["replayed_95_ci_matches_analyze"] is True
    lo98, hi98 = out["multiplicity_sensitivity"]["H5"]["ci"]
    lo95, hi95 = res["hypotheses"]["H5"]["ci"]
    assert lo98 <= lo95 and hi95 <= hi98            # a 98.75% interval contains the 95% one


def test_replication_labels_on_the_original_pattern(session):
    folder, cfg, _ = session
    out = run(folder, cfg, replication_config())
    assert out["labels"] == {"H3": L.SUP, "H4": L.SUP, "H5": L.REF, "H6": L.SUP, "H7": L.SUP}
    assert out["H3_detail"]["decisive"] == 19 and out["H3_detail"]["agreement"] == pytest.approx(18 / 19)
    assert len(out["R3"]) == 8


def test_full_dry_run_passes(tmp_path):
    rep = sim.dry_run(tmp_path / "report.json")
    assert rep["summary"]["result"] == "PASS"
    assert rep["summary"]["scenarios"] == rep["summary"]["scenarios_passed"] == 16
    assert json.loads((tmp_path / "report.json").read_text())["summary"]["failed_checks"] == 0
