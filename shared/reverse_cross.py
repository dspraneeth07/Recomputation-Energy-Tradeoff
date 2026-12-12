"""ReverseCross: predict, before running a workload, whether recomputing activations costs less CPU energy than
storing them, from a ledger of energy coefficients calibrated on microbenchmarks of the same device.

    from shared.reverse_cross import ReverseCrossPredictor

    predictor = ReverseCrossPredictor.from_ledger("results/session/ledger.json", model="nominal")
    prediction = predictor.predict(extra_flops=dF, saved_bytes=S, workload_metadata={"id": "C07"})
    print(prediction.energy_difference, prediction.crossover_band, prediction.predicted_strategy)

Sign convention: dE = E_recompute - E_store. dE < 0 means recomputation costs less energy.

Models held in a ledger (each with bootstrap samples of its coefficients, so their covariance is preserved):
    nominal       dE = a dF + b dB         a: J/FLOP (all FLOPs alike), b: J/byte; for recomputation the
                                           original rule sets dB = -S, S the storage traffic avoided, so
                                           crossover rho* = a / b in bytes/FLOP; recompute wins when S/dF > rho*
                                           (a is calibrated on GEMMs, b on copies larger than the last-level cache)
    flops_only    dE = a dF
    bytes_only    dE = -b S
    cache_aware   dE = a_mm dF_mm + a_ew dF_ew + b_chip dB_logical + b_dram dB_dram + k dN_kernels
                  (dB_dram is a declared estimate unless hardware counters supplied it)

Energy values carry a kind and are never substituted for one another:
    MEASURED   from a validated physical sensor
    PREDICTED  from a ledger model, before the measurement
    ESTIMATED  from a model applied after the fact (for example time x power)
    MISSING    no value
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

KINDS = ("MEASURED", "PREDICTED", "ESTIMATED", "MISSING")
MODEL_FEATURES = {
    "nominal": ("flops", "bytes"),
    "flops_only": ("flops",),
    "bytes_only": ("bytes",),
    "cache_aware": ("f_mm", "f_ew", "b_logical", "b_dram", "n_kernels"),
    "cache_aware_no_dispatch": ("f_mm", "f_ew", "b_logical", "b_dram"),
    "cache_aware_no_dram": ("f_mm", "f_ew", "b_logical", "n_kernels"),
}
DEVICE_KEYS = ("cpu_model", "threads", "llc_bytes")


class IncompatibleLedger(RuntimeError):
    """The ledger was calibrated on a different device or configuration."""


@dataclass
class EnergyValue:
    value: float | None
    ci_low: float | None
    ci_high: float | None
    kind: str
    unit: str = "J"
    source: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown energy kind {self.kind}")
        if self.kind == "MISSING" and self.value is not None:
            raise ValueError("a missing energy value cannot carry a number")

    def sign(self) -> int | None:
        """+1 or -1 when the interval excludes zero, 0 when it contains zero, None when missing."""
        if self.value is None or self.ci_low is None or self.ci_high is None:
            return None
        if self.ci_low > 0:
            return 1
        if self.ci_high < 0:
            return -1
        return 0


@dataclass
class Prediction:
    energy_difference: EnergyValue
    crossover_band: tuple[float, float, float] | None
    workload_ratio: float | None
    predicted_strategy: str
    model: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["crossover_band"] = list(self.crossover_band) if self.crossover_band else None
        return out


@dataclass
class Comparison:
    id: str
    predicted: int | None
    measured: int | None
    status: str          # AGREE, DISAGREE, MEASURED_AMBIGUOUS, PREDICTED_AMBIGUOUS, UNTESTED
    predicted_j: float | None
    measured_j: float | None


def _features(delta: dict[str, float], names: Sequence[str]) -> np.ndarray:
    d = dict(delta)
    d.setdefault("bytes", -d.get("saved_traffic_bytes", 0.0))   # the original rule: dB = -S
    return np.array([float(d[n]) for n in names])


@dataclass
class LedgerModel:
    name: str
    features: list[str]
    coef: list[float]
    samples: list[list[float]]
    fit: dict[str, Any]

    def matrix(self) -> np.ndarray:
        return np.asarray(self.samples, dtype=float)


@dataclass
class Ledger:
    device: dict[str, Any]
    backend: dict[str, Any]
    calibrated_utc: str
    provisional: bool
    models: dict[str, LedgerModel]
    notes: list[str] = field(default_factory=list)

    def to_json(self, path: str | Path) -> None:
        payload = {"device": self.device, "backend": self.backend, "calibrated_utc": self.calibrated_utc,
                   "provisional": self.provisional, "notes": self.notes,
                   "models": {k: asdict(m) for k, m in self.models.items()}}
        Path(path).write_text(json.dumps(payload, indent=1), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "Ledger":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        models = {k: LedgerModel(**m) for k, m in raw["models"].items()}
        return cls(raw["device"], raw["backend"], raw["calibrated_utc"], raw["provisional"], models, raw.get("notes", []))


def check_compatible(ledger: Ledger, device: dict[str, Any] | None) -> list[str]:
    """Differences between the calibration device and the device where predictions will be used."""
    if device is None:
        return []
    return [f"{k}: ledger {ledger.device.get(k)!r}, here {device.get(k)!r}" for k in DEVICE_KEYS
            if k in device and ledger.device.get(k) != device.get(k)]


class ReverseCrossPredictor:
    def __init__(self, ledger: Ledger, model: str = "nominal", interval: float = 0.95) -> None:
        if model not in ledger.models:
            raise KeyError(f"ledger has no model {model}; it has {sorted(ledger.models)}")
        if ledger.backend.get("label") not in ("DIRECT_CPU_ENERGY", "EXTERNAL_MEASUREMENT"):
            raise IncompatibleLedger("the ledger was not calibrated against measured energy")
        self.ledger, self.model, self.interval = ledger, ledger.models[model], interval

    @classmethod
    def from_ledger(cls, ledger_path: str | Path, model: str = "nominal", device: dict[str, Any] | None = None,
                    strict: bool = True) -> "ReverseCrossPredictor":
        ledger = Ledger.from_json(ledger_path)
        issues = check_compatible(ledger, device)
        if issues and strict:
            raise IncompatibleLedger("; ".join(issues))
        p = cls(ledger, model)
        p.compatibility_issues = issues
        return p

    # Crossover threshold of the nominal model
    def crossover(self) -> tuple[float, float, float] | None:
        """rho* = a/b in bytes per FLOP, with a percentile interval over bootstrap samples (covariance kept)."""
        if self.model.name != "nominal":
            return None
        s = self.model.matrix()
        ratio = s[:, 0] / np.where(s[:, 1] > 0, s[:, 1], np.nan)
        a, b = self.model.coef
        q = (1 - self.interval) / 2
        point = a / b if b > 0 else math.inf
        return float(point), float(np.nanquantile(ratio, q)), float(np.nanquantile(ratio, 1 - q))

    # Predict
    def predict(self, extra_flops: float | None = None, saved_bytes: float | None = None,
                delta: dict[str, float] | None = None, workload_metadata: dict[str, Any] | None = None) -> Prediction:
        """Predicted dE per step. Give `extra_flops` and `saved_bytes` (storage traffic avoided) for the nominal
        family of models, or a full `delta` (see shared.memory_accounting.delta) for any model."""
        d = dict(delta or {})
        if extra_flops is not None:
            d["flops"] = float(extra_flops)
        if saved_bytes is not None:
            d["saved_traffic_bytes"] = float(saved_bytes)
        x = _features(d, self.model.features)
        point = float(np.dot(self.model.coef, x))
        draws = self.model.matrix() @ x
        q = (1 - self.interval) / 2
        value = EnergyValue(point, float(np.quantile(draws, q)), float(np.quantile(draws, 1 - q)), "PREDICTED",
                            source=f"ledger:{self.model.name}")
        sign = value.sign()
        strategy = {1: "store", -1: "recompute", 0: "indistinguishable"}[sign]
        ratio = None
        if "flops" in d and "saved_traffic_bytes" in d:
            ratio = math.inf if d["flops"] <= 0 else d["saved_traffic_bytes"] / d["flops"]
        return Prediction(value, self.crossover(), ratio, strategy, self.model.name, dict(workload_metadata or {}))

    # Compare
    @staticmethod
    def compare(prediction: Prediction, measured: EnergyValue, ident: str = "") -> Comparison:
        """Sign comparison. Only a MEASURED value can test a prediction; anything else is UNTESTED."""
        if measured.kind != "MEASURED" or measured.sign() is None:
            return Comparison(ident, prediction.energy_difference.sign(), None, "UNTESTED",
                              prediction.energy_difference.value, None)
        p, m = prediction.energy_difference.sign(), measured.sign()
        if m == 0:
            status = "MEASURED_AMBIGUOUS"
        elif p == 0:
            status = "PREDICTED_AMBIGUOUS"
        else:
            status = "AGREE" if p == m else "DISAGREE"
        return Comparison(ident, p, m, status, prediction.energy_difference.value, measured.value)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def sign_accuracy(comparisons: Iterable[Comparison]) -> dict[str, Any]:
    """Sign agreement over configurations whose measured sign is decisive. A prediction that is itself ambiguous
    counts as wrong (conservative). Balanced accuracy averages the agreement within each measured sign."""
    rows = list(comparisons)
    decisive = [c for c in rows if c.measured in (1, -1)]
    correct = [c for c in decisive if c.status == "AGREE"]
    n, k = len(decisive), len(correct)
    per_class = {}
    for s in (1, -1):
        members = [c for c in decisive if c.measured == s]
        per_class[s] = (sum(c.status == "AGREE" for c in members) / len(members)) if members else None
    present = [v for v in per_class.values() if v is not None]
    confusion = {f"pred{p}_meas{m}": sum(1 for c in rows if c.predicted == p and c.measured == m)
                 for p in (1, 0, -1, None) for m in (1, 0, -1, None)}
    return {"configurations": len(rows), "decisive": n, "correct": k,
            "agreement": (k / n) if n else None, "wilson95": list(wilson(k, n)),
            "measured_ambiguous": sum(c.status == "MEASURED_AMBIGUOUS" for c in rows),
            "predicted_ambiguous": sum(c.status == "PREDICTED_AMBIGUOUS" for c in rows),
            "untested": sum(c.status == "UNTESTED" for c in rows),
            "measured_classes_present": len(present),
            "balanced_accuracy": (sum(present) / len(present)) if present else None,
            "recall_store_cheaper": per_class[1], "recall_recompute_cheaper": per_class[-1],
            "confusion": {k2: v for k2, v in confusion.items() if v}}


# Calibration fit
def fit_models(design: dict[str, np.ndarray], energy: np.ndarray, groups: np.ndarray,
               models: dict[str, tuple[Sequence[str], np.ndarray]], n_boot: int = 2000, seed: int = 0) -> dict[str, LedgerModel]:
    """Non-negative least squares of per-call energy on the kernel features, with a bootstrap over measurement blocks
    (all kernels of a resampled block move together, so coefficient covariance is preserved).

    design: feature name -> per-row value; energy: per-row net joules per call; groups: per-row block index;
    models: model name -> (the features it uses, a boolean mask of the calibration rows it is fitted on)."""
    from scipy.optimize import nnls

    rng = np.random.default_rng(seed)
    blocks = np.unique(groups)
    out: dict[str, LedgerModel] = {}
    for name, (feats, mask) in models.items():
        X = np.column_stack([design[f] for f in feats])[mask]
        y, grp = energy[mask], groups[mask]
        scale = np.where(X.max(axis=0) > 0, X.max(axis=0), 1.0)
        weight = 1.0 / np.maximum(np.abs(y), 1e-12)   # relative errors: kernels differ by orders of magnitude
        coef, _ = nnls((X / scale) * weight[:, None], y * weight)
        coef = coef / scale
        pred = X @ coef
        rel = np.abs(pred - y) / np.maximum(np.abs(y), 1e-12)
        samples = []
        for _ in range(n_boot):
            pick = rng.choice(blocks, size=len(blocks), replace=True)
            idx = np.concatenate([np.flatnonzero(grp == b) for b in pick])
            c, _ = nnls((X[idx] / scale) * weight[idx, None], y[idx] * weight[idx])
            samples.append((c / scale).tolist())
        cond = float(np.linalg.cond(X / scale)) if X.shape[0] >= X.shape[1] else float("inf")
        out[name] = LedgerModel(name, list(feats), coef.tolist(), samples,
                                {"rows": int(mask.sum()), "mean_abs_relative_error": float(rel.mean()),
                                 "max_abs_relative_error": float(rel.max()), "condition_number": cond,
                                 "zero_coefficients": [f for f, c in zip(feats, coef) if c == 0.0]})
    return out
