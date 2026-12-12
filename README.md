<div align="center">

<img src="assets/logo.svg" width="116" alt="ReverseCross logo">

<h1>Activation Recomputation Trades Energy for Memory: A Preregistered Test of the Compute-Memory Energy Balance on a CPU</h1>

<p><em>Does recomputing activations save CPU energy? A preregistered test of the compute-memory energy balance rule on checkpointing and reversible networks.</em></p>

<p>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white" alt="Python: 3.14"></a>
<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch: 2.14"></a>
<a href="#preregistration"><img src="https://img.shields.io/badge/Preregistered-SHA--256-6f42c1" alt="Preregistered: SHA-256"></a>
<a href="tests/"><img src="https://img.shields.io/badge/Tests-25%20passing-2ea44f" alt="Tests: 25 passing"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-0a7bbb" alt="License: Apache 2.0"></a>
</p>

<p><a href="#overview">Overview</a> &nbsp;|&nbsp; <a href="#methodology">Methodology</a> &nbsp;|&nbsp; <a href="#main-results">Results</a> &nbsp;|&nbsp; <a href="#installation">Installation</a> &nbsp;|&nbsp; <a href="#reproducing-the-results">Reproduce</a> &nbsp;|&nbsp; <a href="#repository-structure">Structure</a> &nbsp;|&nbsp; <a href="#researcher">Researcher</a> &nbsp;|&nbsp; <a href="#citation">Citation</a></p>

</div>

---

## Overview

Training frameworks keep activations for the backward pass, recompute them, or rebuild them through invertible layers, and they choose among these options for memory and time. Whether recomputation also saves energy is governed by an old balance rule: extra work that removes memory traffic pays off when the bytes saved per extra FLOP exceed &rho;* = a/b, the ratio of energy per FLOP to energy per byte.

This repository calibrates a and b on CPU microbenchmarks, fixes and hashes every prediction, and then measures 24 preregistered store-versus-recompute configurations.

The Python package is `reversecross` (project name **ReverseCross**).

## Methodology

| | |
|:--|:--|
| **Models** | A residual MLP and a reversible coupling network, PyTorch on the CPU only |
| **Policies** | Storing activations against four recomputation policies on the residual MLP, and reversible reconstruction on the coupling network |
| **Calibration** | Microbenchmarks with analytically known work give energy per FLOP (a) and per byte (b), and the balance point &rho;* = a/b |
| **Predictions** | Every predicted sign and size written and hashed before any confirmatory window |
| **Energy** | CPU package energy (RAPL) in eight randomized blocks with idle subtraction |
| **Evaluation** | Sign accuracy of the rule, error of its energy estimates, and comparison with a cache-aware model and with measured runtime |

<p align="center"><img src="assets/architecture.png" width="86%" alt="Pipeline: calibration, frozen predictions, randomized measured blocks and untimed checks of memory and learning quality."></p>
<p align="center"><sub>Pipeline: calibration, frozen predictions, randomized measured blocks and untimed checks of memory and learning quality.</sub></p>

## Main results

- The calibrated balance point was &rho;* = 0.157 bytes per FLOP (95% interval 0.148 to 0.166).
- **No recomputation policy saved measurable energy.** Of 24 configurations, 19 cost more than storing activations, by up to 253%, and 5 were undecided.
- The rule called the sign of 18 of 19 decisive configurations and priced the expensive policies within a median of 22.4%. Its one distinctive prediction, that recomputing an elementwise activation saves energy, failed: elementwise work cost **64.6 times** as much per FLOP as a matrix product.
- Reversible reconstruction kept 98.6% fewer activations and cost 21.9% to 35.7% more energy.

<p align="center"><img src="assets/GAI-003_fig01_energy-by-strategy.png" width="86%" alt="Measured energy per training step by storage policy."></p>
<p align="center"><sub>Measured energy per training step by storage policy.</sub></p>

## Tech stack

| | |
|:--|:--|
| **Language** | Python 3.14 |
| **Numerical computing** | NumPy, SciPy |
| **Deep learning** | PyTorch, CPU build |
| **Energy measurement** | Intel RAPL package energy, read through the Windows Energy Meter Interface or Linux sysfs, accepted only after a load-response test |
| **Plotting** | matplotlib |
| **Configuration** | PyYAML with JSON Schema validation |
| **Testing** | pytest |
| **Reproducibility** | SHA-256 hashed preregistration, fixed seeds and pinned package versions |

## Installation

The results were produced with Python 3.14 and the exact versions in `requirements.txt`. Any recent CPU runs the tests, the smoke run and the re-analysis. A new measured session needs a readable CPU package energy counter and an otherwise idle machine for about 80 minutes.

```bash
git clone https://github.com/dspraneeth07/recomputation-energy-tradeoff.git
cd recomputation-energy-tradeoff
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

Every block starts from the repository root. These steps need no energy sensor, no GPU and no new training: the
analysis is recomputed from the saved records in `results/` and matches the reported numbers exactly.

**1. Run the tests** <sub>(25 tests)</sub>

```bash
python -m pytest tests -q
```

**2. Check the preregistration hash** <sub>(must match the digest recorded in `metadata.yaml`)</sub>

```bash
python verify_preregistration.py
```

**3. Recompute the session from its raw energy windows** <sub>(reproduces the calibration, every verdict and every prediction error)</sub>

```bash
cd src
python -m reversecross.cli analyze --config config.yaml --session ../results/cpu-session-1
```

## Running the experiment again

A new run follows the same frozen protocol and decision rules, and refuses to start if the preregistration or its
configuration has changed. Measured quantities such as energy and timing depend on the machine, so a new run gives new
values for them.

**Smoke run of the whole pipeline (about a minute, simulated energy, supports no claim)**

```bash
cd src
python -m reversecross.cli smoke --out ../results/smoke
```

**Measured session (otherwise idle machine, about 80 minutes)**

```bash
cd src
python -m reversecross.cli session --config config.yaml --out ../results/my-session
```

The balance-rule predictor (`shared/reverse_cross.py`) and the exact activation-memory accounting (`shared/memory_accounting.py`) have no dependency on the rest of the code and can be used on their own.

## Repository structure

```
recomputation-energy-tradeoff/
├── src/                        # source code
│   ├── jouleledger/            # energy instrument: sensor readers, validation and measurement windows
│   └── reversecross/           # experiment pipeline; `cli.py` is the entry point
├── shared/                     # measurement and accounting modules used by the experiment
├── tests/                      # unit, numerical and end-to-end tests
├── replication/                # preregistered replication: gates, analysis, simulator and tests
├── prereg/                     # preregistration of the replication (PDF)
├── results/                    # every session: raw measurements, run records, analysis outputs and figures
├── inputs/                     # energy coefficients of the companion measurement study, used by one exploratory comparison
├── assets/                     # logo, photo and the figures shown in this README
├── PREREGISTRATION.md          # protocol; the FROZEN block was fixed before the confirmatory run
├── config.yaml                 # preregistered configuration, hashed together with the frozen block
├── config.small.yaml           # small configuration for the smoke run
├── config.pilot.yaml           # configuration of the unmeasured pilot
├── metadata.yaml               # recorded preregistration hashes and run provenance
├── metrics.json                # headline metrics of the reported session
├── verify_preregistration.py   # recomputes the preregistration hashes
├── requirements.txt            # exact package versions
├── conftest.py                 # test configuration
├── CITATION.cff                # citation metadata
└── LICENSE                     # Apache License 2.0
```

## Preregistration

The hypotheses, decision rules, sample size and analysis were written down and hashed before the confirmatory run.
The text between `FROZEN:BEGIN` and `FROZEN:END` in the preregistration is hashed together with its configuration
file using SHA-256, with line endings normalised to LF:

| Files | SHA-256 |
|:--|:--|
| `PREREGISTRATION.md` + `config.yaml` | <code>fbec394e7b2d62140fa5f6be78b4e6a2edd15db1feb04b26112b1a3c0a7b06aa</code> |

Step 2 above recomputes this digest. Every deviation from the protocol is recorded with the session it affected in `results/`.

## Preregistered replication

A second, independent measurement session will test the primary hypothesis again under a new preregistration. It
asks whether the calibrated rule still predicts the sign of the energy difference in at least 80% of the decisive
configurations, and it decides the secondary hypotheses H4 to H7 by their original rules. The session runs the code
of this repository unchanged, with the same configuration and seeds. At most three attempts are made, a new attempt
follows only one refused by a validity gate, and the first valid attempt is the confirmatory one.

The full protocol is [`prereg/Atlas-E2AGI-R-GAI-003-ReverseCross-Preregistration-v1.0.pdf`](prereg/Atlas-E2AGI-R-GAI-003-ReverseCross-Preregistration-v1.0.pdf).
The replication code (gate wrapper, replication analysis, simulator and tests) is in `replication/`.

**OSF registration:** [osf.io/jtfrv](https://osf.io/jtfrv/), DOI [10.17605/OSF.IO/JTFRV](https://doi.org/10.17605/OSF.IO/JTFRV), registered 2026-12-12 before any replication session. Details and the protocol's SHA-256 are in [`prereg/OSF.md`](prereg/OSF.md).

**Timeline:** study conducted 18 November 2026 · code published 12 December 2026 · replication preregistered on OSF 12 December 2026


Every command runs from the repository root:

```bash
pip install -r replication/requirements-replication.txt
python -m replication.hashing --verify     # code gate: must report 0 mismatches
python -m pytest replication/tests         # replication tests
python -m replication.simulate_session     # dry run on simulated sessions, no measurement
```

The first command checks the SHA-256 digests of the code the session runs against the values pinned in the
preregistration. The dry run analyses 16 simulated sessions with planted effects and must report every scenario as
PASS; it rewrites `replication/dryrun/dry_run_report.json` with identical content. A measured attempt is started only
by `python -m replication.launch_attempt`, which refuses to launch unless the digests and the PyTorch build match and
the machine is quiet.

## Reproducibility

| Output | Reproducible? |
|:--|:--|
| Calibration, verdicts and prediction errors | Exactly, from the saved raw energy windows |
| Memory accounting and gradient equivalence | Exactly, given the seeds and library versions |
| Energy readings | No: they depend on the machine and its load |

## Researcher

<table>
<tr>
<td width="168" align="center" valign="top">
<img src="assets/author.jpg" width="150" alt="Dhadi Sai Praneeth Reddy">
</td>
<td valign="top">

**Dhadi Sai Praneeth Reddy**<br>
B.Tech. student, Department of Computer Science and Engineering<br>
Vasavi College of Engineering (Autonomous), Hyderabad, India

Research on the measurement of general intelligence and its physical cost, energy-aware machine learning, agentic and multi-agent AI systems, cognitive security and sovereign language models. Every study is run under a preregistered protocol, and its code, raw measurements and analysis are released in full.

<a href="mailto:dspraneeth07@gmail.com">dspraneeth07@gmail.com</a> &nbsp;|&nbsp; <a href="https://orcid.org/0009-0002-1272-4666">ORCID 0009-0002-1272-4666</a> &nbsp;|&nbsp; <a href="https://dspraneeth07.in">dspraneeth07.in</a> &nbsp;|&nbsp; <a href="https://github.com/dspraneeth07">GitHub</a>

</td>
</tr>
</table>

## Citation

If you use this code or these results, please cite:

```bibtex
@misc{reddy2026recomputation,
  author       = {Dhadi Sai Praneeth Reddy},
  title        = {Activation Recomputation Trades Energy for Memory: A Preregistered Test of the Compute-Memory Energy Balance on a CPU},
  year         = {2026},
  howpublished = {\url{https://github.com/dspraneeth07/recomputation-energy-tradeoff}},
  note         = {Code, data and preregistration}
}
```

Machine-readable metadata is in `CITATION.cff`.

## License

Code: Apache License 2.0 (`LICENSE`). Documentation, figures and results: CC BY 4.0.
