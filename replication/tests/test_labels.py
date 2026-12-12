"""Six-label ordering truth table and the per-hypothesis rules."""
import itertools

import numpy as np
import pytest

from replication import labels as L
from reversecross.analysis import h3 as package_h3
from shared.reverse_cross import wilson

CFG = {"statistics": {"sign_threshold": 0.8, "min_decisive_fraction": 0.6}}


@pytest.mark.parametrize("flags", list(itertools.product([False, True], repeat=5)))
def test_ordered_label_truth_table(flags):
    """All 32 combinations: the label is the first true condition in the frozen order, INCONCLUSIVE if none."""
    c = L.Conditions(*flags)
    expected = next((lab for flag, lab in zip(flags, L.ORDER[:5]) if flag), L.INC)
    assert L.ordered_label(c) == expected
    assert L.ordered_label(c) in L.LABELS


def test_order_is_frozen():
    assert L.ORDER == ("INVALID EXPERIMENT", "NOT IDENTIFIABLE", "SUPPORTED", "REFUTED", "EQUIVALENT WITHIN BOUNDS",
                       "INCONCLUSIVE")
    assert L.PACKAGE_TO_PROTOCOL["AMBIGUOUS"] == L.INC
    assert L.PACKAGE_TO_PROTOCOL["NOT_IDENTIFIABLE"] == L.NID


@pytest.mark.parametrize("k, n, label", [
    (16, 19, L.SUP), (15, 19, L.INC), (12, 19, L.INC), (11, 19, L.REF),
    (12, 15, L.SUP), (9, 15, L.INC), (8, 15, L.REF), (20, 24, L.SUP), (16, 24, L.INC), (15, 24, L.REF),
    (14, 14, L.NID), (0, 14, L.NID),
])
def test_h3_thresholds_from_the_preregistration(k, n, label):
    """Section 5: SUPPORTED needs 16/19, 12/15 or 20/24; REFUTED needs at most 11/19, 8/15 or 15/24;
    fewer than 15 decisive of 24 is NOT IDENTIFIABLE."""
    lo, hi = wilson(k, n)
    got = L.h3_label(valid=True, decisive=n, configurations=24, agreement=k / n, wilson_upper=hi)
    assert got == label


def test_h3_invalid_and_leakage_take_precedence():
    lo, hi = wilson(19, 19)
    assert L.h3_label(valid=False, decisive=19, configurations=24, agreement=1.0, wilson_upper=hi) == L.INV
    assert L.h3_label(valid=True, decisive=19, configurations=24, agreement=1.0, wilson_upper=hi,
                      predictions_ok=False) == L.NID


def test_h3_agrees_with_the_package_rule_everywhere():
    """Every (correct, decisive) pair over 24 configurations: the protocol label equals the package decision."""
    for n in range(0, 25):
        for k in range(0, n + 1):
            lo, hi = wilson(k, n)
            acc = {"configurations": 24, "decisive": n, "agreement": (k / n) if n else None,
                   "wilson95": [lo, hi], "balanced_accuracy": None, "measured_classes_present": 1}
            if n == 0:
                continue  # the package needs at least one decisive configuration to form a ratio
            pkg = L.PACKAGE_TO_PROTOCOL[package_h3(acc, CFG)["decision"]]
            ours = L.h3_label(valid=True, decisive=n, configurations=24, agreement=k / n, wilson_upper=hi)
            assert pkg == ours, (k, n)


def test_wilson_matches_closed_form():
    k, n, z = 16, 19, 1.959964
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert wilson(k, n) == pytest.approx((centre - half, centre + half))
    assert wilson(16, 19) == pytest.approx((0.624, 0.945), abs=5e-4)


@pytest.mark.parametrize("ps, complete, label", [
    ([0.0001, 0.9, 0.9, 0.9], True, L.SUP), ([0.0124, 0.9, 0.9, 0.9], True, L.SUP),
    ([0.0125, 0.9, 0.9, 0.9], True, L.INC), ([0.051, 0.06, 0.9, 0.5], True, L.REF),
    ([0.05, 0.06, 0.9, 0.5], True, L.INC), ([0.0001], False, L.NID),
])
def test_h4_rule(ps, complete, label):
    assert L.h4_label(valid=True, p_values=ps, complete=complete) == label


def test_bonferroni_levels():
    """Section 6: 0.05 over four policies is 0.0125; over four secondary hypotheses 0.003125 and 98.75%."""
    assert 0.05 / 4 == pytest.approx(0.0125)
    assert 0.0125 / 4 == pytest.approx(0.003125)
    assert 1 - 0.05 / 4 == pytest.approx(0.9875)
    assert L.h4_label(valid=True, p_values=[0.004, 0.9, 0.9, 0.9], complete=True, alpha=0.003125) == L.INC
    assert L.h4_label(valid=True, p_values=[0.003, 0.9, 0.9, 0.9], complete=True, alpha=0.003125) == L.SUP


@pytest.mark.parametrize("ci, bound, label", [
    ((0.01, 0.2), 0.05, L.SUP), ((-0.2, -0.01), 0.05, L.REF), ((-0.01, 0.02), 0.05, L.EQV),
    ((-0.06, 0.02), 0.05, L.INC), ((-0.01, 0.06), 0.05, L.INC), ((-0.05, 0.05), 0.05, L.EQV),
    ((0.0, 0.01), 0.05, L.EQV), ((-0.01, 0.02), None, L.INC), (None, 0.05, L.NID),
])
def test_h5_rule(ci, bound, label):
    assert L.h5_label(valid=True, ci=ci, bound=bound) == label


def test_h5_invalid_first():
    assert L.h5_label(valid=False, ci=(0.01, 0.2), bound=0.05) == L.INV


@pytest.mark.parametrize("red, signs, err, label", [
    ([0.98, 0.98, 0.98], [1, 1, 1], True, L.SUP), ([0.98, 0.98, 0.98], [0, 1, 0], True, L.SUP),
    ([0.98, 0.4, 0.98], [1, 1, 1], True, L.REF), ([0.98, 0.98, 0.98], [-1, -1, -1], True, L.REF),
    ([0.98, 0.98, 0.98], [0, 0, 0], True, L.INC), ([0.98, 0.98, 0.98], [1, 1, 1], False, L.INC),
    ([0.98, 0.98, 0.98], [-1, 0, -1], True, L.INC),
])
def test_h6_rule(red, signs, err, label):
    assert L.h6_label(valid=True, available=True, reductions=red, energy_signs=signs,
                      float32_error_nonzero=err) == label


def test_h6_not_identifiable_without_data():
    assert L.h6_label(valid=True, available=False, reductions=[], energy_signs=[], float32_error_nonzero=True) == L.NID


@pytest.mark.parametrize("st, label", [
    (["IMPROVES", "WORSE"], L.SUP), (["WORSE", "WORSE"], L.REF), (["WORSE", "NO_DIFFERENCE"], L.INC),
    (["NO_DIFFERENCE"], L.INC), ([], L.NID),
])
def test_h7_rule(st, label):
    assert L.h7_label(valid=True, statuses=st) == label


def test_study_label_from_attempts():
    assert L.study_label([None, L.REF], False) == L.REF
    assert L.study_label([None, None], False) is None
    assert L.study_label([None, None, None], True) == L.INV
