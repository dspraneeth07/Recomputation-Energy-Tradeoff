"""The six protocol outcomes and the order in which their conditions are checked (preregistration, Section 8).

Every hypothesis gets exactly one of the six labels. Conditions are checked in the fixed order
INVALID EXPERIMENT, NOT IDENTIFIABLE, SUPPORTED, REFUTED, EQUIVALENT WITHIN BOUNDS, INCONCLUSIVE; the first condition
that holds gives the label, and INCONCLUSIVE is the remainder, so there is no gap and no overlap.

The package ``reversecross`` writes AMBIGUOUS for INCONCLUSIVE and NOT_IDENTIFIABLE for NOT IDENTIFIABLE; the
functions here re-express its decisions in the protocol's vocabulary and add the protocol conditions the package
does not check (H5 equivalence, the H4/H6/H7 identifiability conditions, prediction leakage, attempt validity).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

INV = "INVALID EXPERIMENT"
NID = "NOT IDENTIFIABLE"
SUP = "SUPPORTED"
REF = "REFUTED"
EQV = "EQUIVALENT WITHIN BOUNDS"
INC = "INCONCLUSIVE"
ORDER: tuple[str, ...] = (INV, NID, SUP, REF, EQV, INC)
LABELS = frozenset(ORDER)

PACKAGE_TO_PROTOCOL = {"SUPPORTED": SUP, "REFUTED": REF, "AMBIGUOUS": INC, "NOT_IDENTIFIABLE": NID}


@dataclass(frozen=True)
class Conditions:
    """Truth values of the five explicit outcome conditions of one hypothesis; INCONCLUSIVE is the remainder."""
    invalid: bool = False
    not_identifiable: bool = False
    supported: bool = False
    refuted: bool = False
    equivalent: bool = False


def ordered_label(c: Conditions) -> str:
    """The first condition that holds, in the frozen order; INCONCLUSIVE when none holds."""
    for flag, label in ((c.invalid, INV), (c.not_identifiable, NID), (c.supported, SUP), (c.refuted, REF),
                        (c.equivalent, EQV)):
        if flag:
            return label
    return INC


def h3_label(*, valid: bool, decisive: int, configurations: int, agreement: float | None,
             wilson_upper: float | None, predictions_ok: bool = True, threshold: float = 0.8,
             min_decisive_fraction: float = 0.6) -> str:
    """H3: NID if fewer than 60% of configurations are decisive or the predictions fail the leakage check;
    SUPPORTED if A >= 0.8; REFUTED if the Wilson upper bound < 0.8; otherwise INCONCLUSIVE. No EQV for H3."""
    nid = (not predictions_ok) or decisive < min_decisive_fraction * configurations or agreement is None
    return ordered_label(Conditions(
        invalid=not valid, not_identifiable=nid,
        supported=(agreement is not None and agreement >= threshold),
        refuted=(wilson_upper is not None and wilson_upper < threshold)))


def h4_label(*, valid: bool, p_values: Sequence[float], complete: bool, alpha: float = 0.0125,
             refute_above: float = 0.05) -> str:
    """H4: NID if some policy lacks six shapes with two or more blocks; SUPPORTED if min p < alpha;
    REFUTED if every p > 0.05; otherwise INCONCLUSIVE. No EQV for H4."""
    ps = list(p_values)
    return ordered_label(Conditions(
        invalid=not valid, not_identifiable=(not complete or not ps),
        supported=bool(ps) and min(ps) < alpha,
        refuted=bool(ps) and all(p > refute_above for p in ps)))


def h5_label(*, valid: bool, ci: tuple[float, float] | None, bound: float | None) -> str:
    """H5: NID if either model's predictions are missing (ci is None); SUPPORTED if the lower bound > 0;
    REFUTED if the upper bound < 0; EQV if the interval contains zero and lies within +-bound; else INCONCLUSIVE."""
    if ci is None:
        return ordered_label(Conditions(invalid=not valid, not_identifiable=True))
    lo, hi = ci
    eqv = bound is not None and lo <= 0.0 <= hi and -bound <= lo and hi <= bound
    return ordered_label(Conditions(invalid=not valid, supported=lo > 0, refuted=hi < 0, equivalent=eqv))


def h6_label(*, valid: bool, available: bool, reductions: Sequence[float], energy_signs: Sequence[int],
             float32_error_nonzero: bool) -> str:
    """H6: SUPPORTED if every reversible shape keeps >= 50% fewer activations, the reconstruct-minus-store interval
    is above zero on at least one shape, and the float32 reconstruction error is non-zero; REFUTED if a reduction is
    below 50% or the interval is below zero on every shape; NID if the sweep or the reversible cells are missing."""
    red, sig = list(reductions), list(energy_signs)
    ok = available and bool(red) and bool(sig)
    mem_ok = ok and all(r >= 0.5 for r in red)
    return ordered_label(Conditions(
        invalid=not valid, not_identifiable=not ok,
        supported=mem_ok and any(s == 1 for s in sig) and float32_error_nonzero,
        refuted=ok and ((not mem_ok) or all(s == -1 for s in sig))))


def h7_label(*, valid: bool, statuses: Iterable[str], predictions_ok: bool = True) -> str:
    """H7: statuses are those of the feasible nominal-ledger cases (IMPROVES, WORSE, NO_DIFFERENCE). NID if there is
    no feasible case or the predictions fail the leakage check; SUPPORTED if any case IMPROVES; REFUTED if every case
    is WORSE; otherwise INCONCLUSIVE."""
    st = list(statuses)
    return ordered_label(Conditions(
        invalid=not valid, not_identifiable=(not st) or not predictions_ok,
        supported=any(s == "IMPROVES" for s in st),
        refuted=bool(st) and all(s == "WORSE" for s in st)))


def study_label(attempt_labels: Sequence[str | None], attempts_exhausted: bool) -> str | None:
    """Study-level label of one hypothesis: the label from the first valid attempt; INVALID EXPERIMENT when every
    allowed attempt was refused; None while attempts remain. ``attempt_labels`` holds, per attempt in order, the
    hypothesis label or None for a refused attempt."""
    for lab in attempt_labels:
        if lab is not None:
            return lab
    return INV if attempts_exhausted else None
