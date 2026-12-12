"""Run in a fresh process: peak operating-system memory of one training step of one cell.

    python -m reversecross.peak_worker <family> <width> <batch> <depth> <policy> <segment|0> <threads>

Prints JSON with the resident memory before the step and the peak during it. On Windows the peak is the
process's peak working set; on Linux it is ru_maxrss. Because the process is fresh, the allocator has cached
nothing before the step, so the increase covers activations, gradients, temporaries and the optimizer state that
the first step allocates; the optimizer state is the same for every policy of a shape.
"""
from __future__ import annotations

import json
import sys

import psutil


def _peak_bytes() -> int:
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return int(info.peak_wset)
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def main(argv: list[str]) -> int:
    family, width, batch, depth, policy, segment, threads = argv
    import torch

    torch.set_num_threads(int(threads))
    from reversecross.models import Trainer
    from shared.memory_accounting import MLPSpec, RevSpec

    spec = (MLPSpec if family == "mlp" else RevSpec)(int(width), int(batch), int(depth))
    trainer = Trainer(family, spec, policy, 0, segment=int(segment) or None)
    before_rss = psutil.Process().memory_info().rss
    before_peak = _peak_bytes()
    trainer.step()
    after_peak = _peak_bytes()
    print(json.dumps({"rss_before": before_rss, "peak_before": before_peak, "peak_after": after_peak,
                      "step_peak_increase": max(0, after_peak - max(before_rss, 0)),
                      "measure": "peak_wset" if sys.platform == "win32" else "ru_maxrss"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
