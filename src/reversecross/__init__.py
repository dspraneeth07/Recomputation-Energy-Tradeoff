"""ReverseCross: when does recomputing or reconstructing activations cost less CPU energy than storing them?

CPU only. The reusable parts live in the repository's `shared` folder:

    shared/memory_accounting.py   analytic FLOPs, logical bytes, DRAM estimates and saved activations per policy
    shared/reverse_cross.py       the calibrated ledger and ReverseCrossPredictor (predict, compare, accuracy)
    shared/energy_ledger.py       the GAI-001 energy instrument (RAPL), used unchanged

This package holds the experiment: models and policies, calibration kernels, the measured session, the untimed
checks, the analysis of the preregistered hypotheses and the reporting.
"""
from . import _paths  # noqa: F401
from shared.reverse_cross import EnergyValue, Ledger, Prediction, ReverseCrossPredictor

__version__ = "1.0.0"
__all__ = ["EnergyValue", "Ledger", "Prediction", "ReverseCrossPredictor", "__version__"]
