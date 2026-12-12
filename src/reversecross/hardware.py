"""Hardware characterization: the GAI-001 probe plus cache sizes, the PyTorch build and measured throughput.

Cache sizes come from the operating system (Win32_CacheMemory on Windows, sysfs on Linux). Nothing is assumed:
an unreadable value is recorded as None, and the last-level cache used by the DRAM estimate then comes from the
configuration, which says so in the record.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import _paths  # noqa: F401


def _windows_caches() -> list[dict[str, Any]]:
    cmd = ["powershell", "-NoProfile", "-Command",
           "Get-CimInstance Win32_CacheMemory | Select-Object Level,InstalledSize,Purpose | ConvertTo-Json"]
    raw = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    items = json.loads(raw) if raw.strip() else []
    items = items if isinstance(items, list) else [items]
    # Win32 levels: 3 = L1, 4 = L2, 5 = L3; InstalledSize is in KiB
    names = {3: "L1", 4: "L2", 5: "L3"}
    return [{"level": names.get(i.get("Level"), str(i.get("Level"))), "bytes": int(i["InstalledSize"]) * 1024,
             "purpose": i.get("Purpose")} for i in items if i.get("InstalledSize")]


def _linux_caches() -> list[dict[str, Any]]:
    out = []
    for idx in sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index*")):
        try:
            level = (idx / "level").read_text().strip()
            kind = (idx / "type").read_text().strip()
            size = (idx / "size").read_text().strip()
            mult = 1024 * 1024 if size.endswith("M") else 1024 if size.endswith("K") else 1
            out.append({"level": f"L{level}", "bytes": int(size.rstrip("KM")) * mult, "purpose": kind,
                        "shared_cpu_list": (idx / "shared_cpu_list").read_text().strip()})
        except (OSError, ValueError):
            continue
    return out


def caches() -> list[dict[str, Any]]:
    try:
        return _windows_caches() if sys.platform == "win32" else _linux_caches()
    except Exception:  # informative only
        return []


def last_level_cache_bytes(found: list[dict[str, Any]], fallback: int) -> tuple[int, str]:
    l3 = [c["bytes"] for c in found if c["level"] == "L3"]
    if l3:
        return max(l3), "operating system"
    l2 = [c["bytes"] for c in found if c["level"] == "L2"]
    if l2:
        return max(l2), "operating system (no L3 reported; largest L2)"
    return fallback, "configuration fallback (cache size not readable)"


def torch_build() -> dict[str, Any]:
    import torch

    cfg = torch.__config__.show()
    return {"version": torch.__version__, "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "mkl": torch.backends.mkl.is_available(), "mkldnn": torch.backends.mkldnn.is_available(),
            "openmp": torch.backends.openmp.is_available(),
            "blas": "MKL" if "BLAS_INFO=mkl" in cfg or "USE_MKL=ON" in cfg else "other",
            "parallel_info": torch.__config__.parallel_info()}


def throughput(threads: int, seconds: float = 2.0) -> dict[str, float]:
    """Effective FLOP rate of a 1024 GEMM and bandwidth of a 512 MB copy (time only, no energy)."""
    import torch

    torch.set_num_threads(threads)
    a, b = torch.randn(1024, 1024), torch.randn(1024, 1024)
    c = torch.empty(1024, 1024)
    torch.mm(a, b, out=c)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        torch.mm(a, b, out=c)
        n += 1
    flops = 2 * 1024 ** 3 * n / (time.perf_counter() - t0)
    src, dst = torch.ones(64 * 2 ** 20), torch.empty(64 * 2 ** 20)
    dst.copy_(src)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        dst.copy_(src)
        n += 1
    bw = 2 * src.numel() * 4 * n / (time.perf_counter() - t0)
    return {"gemm1024_flops_per_s": flops, "copy512mb_bytes_per_s": bw}


def characterize(threads: int, llc_fallback: int, measure_throughput: bool = True) -> dict[str, Any]:
    from shared.energy_ledger import _SOURCE  # noqa: F401  (makes jouleledger importable)
    from jouleledger.hardware import detect_hardware
    import psutil

    found = caches()
    llc, llc_source = last_level_cache_bytes(found, llc_fallback)
    out: dict[str, Any] = {"caches": found, "llc_bytes": llc, "llc_source": llc_source,
                           "platform": platform.platform(), "python": platform.python_version()}
    try:
        out["gai001_probe"] = detect_hardware().to_dict()
        out["cpu_model"] = out["gai001_probe"]["cpu_model"]
    except Exception as error:  # informative only
        out["gai001_probe"] = {"error": str(error)}
        out["cpu_model"] = platform.processor() or "unknown"
    try:
        freq = psutil.cpu_freq()
        out["cpu_frequency_mhz"] = {"current": freq.current, "min": freq.min, "max": freq.max} if freq else None
    except Exception:
        out["cpu_frequency_mhz"] = None
    out["logical_cpus"] = os.cpu_count()
    out["ram_bytes"] = psutil.virtual_memory().total
    out["torch"] = torch_build()
    if measure_throughput:
        out["throughput"] = throughput(threads)
    return out
