"""Energy backends. The measuring code is the shared GAI-001 instrument (`shared.energy_ledger`); this module only
labels what it returns.

    DIRECT_CPU_ENERGY         on-chip CPU energy counter (RAPL) that passed the GAI-001 load-response validation
    EXTERNAL_MEASUREMENT      a calibrated external power meter (accepted by the label set; none on this host)
    COMPUTATIONAL_PROXY_ONLY  time, CPU time, FLOPs and bytes; never joules
    ENERGY_NOT_AVAILABLE      nothing usable

A proxy never carries joules, and no runtime is ever converted into a measured energy.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import psutil

from . import _paths  # noqa: F401

LABELS = ("DIRECT_CPU_ENERGY", "EXTERNAL_MEASUREMENT", "COMPUTATIONAL_PROXY_ONLY", "ENERGY_NOT_AVAILABLE")
MEASURED = ("DIRECT_CPU_ENERGY", "EXTERNAL_MEASUREMENT")


@dataclass
class WindowResult:
    wall_s: float
    cpu_s: float
    calls: int
    foreign_cores: float
    energy_j: float | None
    label: str
    source_tag: str

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"unknown energy label {self.label}")
        if self.label not in MEASURED and self.energy_j is not None:
            raise ValueError(f"{self.label} must not carry joules")


class RaplBackend:
    label = "DIRECT_CPU_ENERGY"

    def __init__(self, validation: dict[str, Any] | None = None) -> None:
        from shared.energy_ledger import MEASURED_TAGS, open_meter

        self.meter, self.report = open_meter(validation)
        if self.meter.backend is None or self.meter.source_tag not in MEASURED_TAGS:
            raise RuntimeError("no validated CPU energy counter: " + "; ".join(self.report.reasons))
        self.source_tag = self.meter.source_tag

    def measure(self, fn: Callable[[], Any], min_seconds: float) -> WindowResult:
        w = self.meter.measure(fn, min_seconds)
        return WindowResult(w.wall_s, w.cpu_s, w.calls, w.foreign_cores, w.energy_total_j, self.label, self.source_tag)

    def describe(self) -> dict[str, Any]:
        return {"label": self.label, "source_tag": self.source_tag, "instrument": self.report.to_dict()}


class ProxyBackend:
    label = "COMPUTATIONAL_PROXY_ONLY"
    source_tag = "NOT_MEASURED"

    def measure(self, fn: Callable[[], Any], min_seconds: float) -> WindowResult:
        cpu0, busy0, t0, calls = time.process_time(), sum(psutil.cpu_times()[:2]), time.perf_counter(), 0
        while True:
            fn()
            calls += 1
            if time.perf_counter() - t0 >= min_seconds:
                break
        wall = time.perf_counter() - t0
        own = time.process_time() - cpu0
        foreign = max(sum(psutil.cpu_times()[:2]) - busy0 - own, 0.0) / wall
        return WindowResult(wall, own, calls, foreign, None, self.label, self.source_tag)

    def describe(self) -> dict[str, Any]:
        return {"label": self.label, "source_tag": self.source_tag}


def open_backend(validation: dict | None = None, require_measured: bool = False):
    """The validated CPU counter when available; otherwise the proxy, or an error when measurement is required."""
    try:
        backend = RaplBackend(validation)
        return backend, backend.describe()
    except Exception as error:  # no counter, no permission, or validation failed
        if require_measured:
            raise RuntimeError(f"direct CPU energy is required but unavailable: {error}") from error
        proxy = ProxyBackend()
        return proxy, {**proxy.describe(), "reason": str(error)}
