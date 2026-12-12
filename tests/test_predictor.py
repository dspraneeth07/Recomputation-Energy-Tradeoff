"""The ledger and ReverseCrossPredictor: provenance, kinds of energy, signs and accuracy."""
import numpy as np
import pytest

from shared.reverse_cross import (Comparison, EnergyValue, IncompatibleLedger, Ledger, LedgerModel,
                                  ReverseCrossPredictor, fit_models, sign_accuracy, wilson)
from reversecross.backends import WindowResult

DEVICE = {"cpu_model": "test cpu", "threads": 4, "llc_bytes": 1 << 25}


def ledger(tmp_path, label="DIRECT_CPU_ENERGY"):
    rng = np.random.default_rng(0)
    a, b = 2e-10, 5e-10
    samples = np.column_stack([a * (1 + 0.01 * rng.standard_normal(500)), b * (1 + 0.01 * rng.standard_normal(500))])
    m = LedgerModel("nominal", ["flops", "bytes"], [a, b], samples.tolist(), {})
    led = Ledger(DEVICE, {"label": label, "source_tag": "x"}, "2026-11-18T00:00:00+00:00", True, {"nominal": m})
    path = tmp_path / "ledger.json"
    led.to_json(path)
    return path


def test_round_trip_and_prediction_signs(tmp_path):
    p = ReverseCrossPredictor.from_ledger(ledger(tmp_path), device=DEVICE)
    rho, lo, hi = p.crossover()
    assert rho == pytest.approx(0.4) and lo < rho < hi
    cheap = p.predict(extra_flops=1e6, saved_bytes=1e7)        # S/dF = 10 > rho*
    dear = p.predict(extra_flops=1e9, saved_bytes=1e6)
    assert cheap.predicted_strategy == "recompute" and cheap.energy_difference.value < 0
    assert dear.predicted_strategy == "store" and dear.energy_difference.kind == "PREDICTED"


def test_incompatible_device_is_refused(tmp_path):
    with pytest.raises(IncompatibleLedger):
        ReverseCrossPredictor.from_ledger(ledger(tmp_path), device={**DEVICE, "threads": 8})


def test_ledger_without_measured_energy_is_refused(tmp_path):
    with pytest.raises(IncompatibleLedger):
        ReverseCrossPredictor.from_ledger(ledger(tmp_path, "COMPUTATIONAL_PROXY_ONLY"))


def test_only_measured_energy_tests_a_prediction(tmp_path):
    p = ReverseCrossPredictor.from_ledger(ledger(tmp_path))
    pred = p.predict(extra_flops=1e9, saved_bytes=1e6)
    est = EnergyValue(0.1, 0.05, 0.15, "ESTIMATED")
    assert ReverseCrossPredictor.compare(pred, est).status == "UNTESTED"
    meas = EnergyValue(0.1, 0.05, 0.15, "MEASURED")
    assert ReverseCrossPredictor.compare(pred, meas).status == "AGREE"
    amb = EnergyValue(0.1, -0.05, 0.15, "MEASURED")
    assert ReverseCrossPredictor.compare(pred, amb).status == "MEASURED_AMBIGUOUS"


def test_missing_energy_cannot_carry_a_number_and_proxy_cannot_carry_joules():
    with pytest.raises(ValueError):
        EnergyValue(1.0, None, None, "MISSING")
    with pytest.raises(ValueError):
        WindowResult(1.0, 1.0, 1, 0.0, 3.0, "COMPUTATIONAL_PROXY_ONLY", "NOT_MEASURED")


def test_sign_accuracy_excludes_ambiguous_measurements_and_counts_ambiguous_predictions_wrong():
    rows = [Comparison("a", 1, 1, "AGREE", 1, 1), Comparison("b", -1, 1, "DISAGREE", -1, 1),
            Comparison("c", 1, 0, "MEASURED_AMBIGUOUS", 1, 0), Comparison("d", 0, -1, "PREDICTED_AMBIGUOUS", 0, -1)]
    acc = sign_accuracy(rows)
    assert acc["decisive"] == 3 and acc["correct"] == 1 and acc["measured_ambiguous"] == 1
    lo, hi = wilson(16, 20)
    assert lo == pytest.approx(0.584, abs=1e-3) and hi == pytest.approx(0.919, abs=1e-3)


def test_fit_recovers_known_coefficients_with_block_bootstrap():
    rng = np.random.default_rng(1)
    F = np.tile([1e9, 2e9, 0, 0], 5)
    B = np.tile([1e6, 2e6, 1e8, 2e8], 5)
    groups = np.repeat(np.arange(5), 4)
    E = 2e-10 * F + 5e-10 * B
    E = E * (1 + 0.001 * rng.standard_normal(len(E)))
    m = fit_models({"flops": F, "bytes": B}, E, groups, {"nominal": (("flops", "bytes"), np.ones(len(E), bool))}, 200, 0)
    a, b = m["nominal"].coef
    assert a == pytest.approx(2e-10, rel=0.01) and b == pytest.approx(5e-10, rel=0.01)
    assert len(m["nominal"].samples) == 200
