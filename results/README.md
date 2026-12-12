# Results: ReverseCross

| Folder | Session | Use |
|---|---|---|
| [`attempt-1-aborted/`](attempt-1-aborted/) | stopped after 2 of 8 confirmatory blocks: reference CV 0.11, above the limit, while a browser was in use; no outcome looked at | never analysed |
| [`cpu-session-1/`](cpu-session-1/) | confirmatory: 5 calibration blocks, predictions hashed, 8 confirmatory blocks | every preregistered decision |
| [`pilot-1/`](pilot-1/) | pilot: 2 calibration and 2 confirmatory blocks, 4 s windows | feasibility only; never pooled |

Each session folder holds `windows.csv.gz` (raw windows), `calibration_rows.json`, `ledger.json`, `predictions.json`, `costs.json`, `untimed.json`, `session.json`, and the outputs of `analyze`: `analysis.json`, `metrics.json`, `numbers.tex` and `figures/`.

Part of [GAI-003](../../README.md). Problem card: [GAI-003](../../PROBLEM.md).
