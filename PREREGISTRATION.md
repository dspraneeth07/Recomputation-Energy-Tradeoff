# Preregistration: GAI-003 ReverseCross

| | |
|---|---|
| State | Frozen before the confirmatory session |
| Frozen at | 2026-11-18 |
| sha256 | Recorded in `metadata.yaml` at freezing; covers the block below and `config.yaml` |

The text between the FROZEN markers, together with `config.yaml`, is hashed. It is never edited after freezing; any change is reported below as an amendment, with its date and whether data had been seen.

<!-- FROZEN:BEGIN -->
## Research question

Can the sign of E_recompute - E_store, the CPU energy difference between recomputing activations and storing them for the backward pass, be predicted before a training workload runs, from energy coefficients calibrated on microbenchmarks of the same CPU? And what do reversible reconstruction and a strategy-selecting policy cost and save?

## Prior work that fixes the claim

Choi, Bedard, Fowler and Vuduc (2013) fit E = W eps_flop + Q eps_mem + pi0 T on microbenchmarks and give the condition under which extra work that removes memory traffic saves energy; the crossover rho* = a/b used here is the reciprocal of their energy-balance point. Patil et al. (2022, POET) choose rematerialization against paging for energy on edge devices. This study is therefore a preregistered test of an existing rule, in a setting where it has not been tested: activation storage, recomputation and reversible reconstruction in training, on an x86 client CPU with RAPL package energy, with every sign predicted before it is measured.

## Scope of every energy claim

Energy is CPU package energy from RAPL, read through the Windows Energy Meter Interface (or Linux sysfs) and validated by the GAI-001 load-response test. It excludes DRAM devices, storage, display, network and power conversion, so a byte coefficient covers only on-package data movement and whatever package activity the traffic causes. Net energy is window energy minus the block's idle power times the window duration. No claim is made about wall power, other CPUs, GPUs or other software stacks. A result on this CPU is not a universal law.

## Strategies and configurations

Residual MLP: L blocks y = x + W2 gelu(W1 x + b1) + b2, hidden width 4d, a linear head, cross-entropy on a fixed Gaussian-mixture task, SGD with momentum 0.9 and learning rate 0.02, float32, PyTorch eager mode on the CPU, 4 threads pinned to performance cores. Policies:

- store: autograd keeps x, u = W1 x + b1 and z = gelu(u) of every block;
- selective: z is not kept and is recomputed from u in the backward pass;
- block: every block is checkpointed (only its input is kept);
- segment: segments of ceil(sqrt(L)) blocks are checkpointed;
- quadratic: only the network input is kept; block i is recomputed from the input in the backward pass.

Six shapes (width d, batch B, depth L): S1 (256, 64, 8), S2 (256, 1024, 8), S3 (512, 256, 4), S4 (512, 256, 16), S5 (1024, 64, 8), S6 (1024, 512, 8). The 24 confirmatory configurations C01 to C24 are every shape with every recomputation policy, each compared with store on the same shape. All five policies compute identical gradients (verified bit for bit).

Reversible coupling network (Gomez et al. 2017): L blocks y1 = x1 + F(x2), y2 = x2 + G(y1), F and G of the MLP form on half the width. Policies store, block (per-block checkpoint) and reconstruct (only the output is kept; inputs are rebuilt as x2 = y2 - G(y1), x1 = y1 - F(x2)). Shapes R1 (256, 256, 8), R2 (512, 512, 8), R3 (1024, 256, 8).

## Counting conventions (declared, not physical)

A matrix product of (m x k) by (k x n) is 2mkn FLOPs; an elementwise kernel is one FLOP per output element whatever function it applies. Logical bytes are the reads and writes of every kernel, once. The storage traffic avoided by a policy is S = 2 x (activation bytes it does not keep), one write and one read. The DRAM estimate counts S as DRAM traffic only when the saved activations of the store policy exceed the last-level cache reported by the operating system; no hardware cache counter is read, so every cache-level quantity is an estimate.

## Calibration and prediction protocol

1. Calibration blocks (5): idle, a fixed 1024 GEMM as reference kernel, and ten microbenchmarks in shuffled order: GEMMs of 512, 1024 and 2048; copies with footprints of 32 KiB, 1 MiB, 16 MiB and 512 MiB; GELU over 16 MiB and 512 MiB; and a one-element addition that measures kernel dispatch. Each gets an unmeasured call and two windows of at least 3 s.
2. Ledger fit: non-negative least squares on relative errors, with 2,000 block-bootstrap refits (all kernels of a resampled block move together, so the covariance of the coefficients is kept).
   - nominal (the original rule, primary): dE = a dF + b dB with dB = -S; a and b fitted on the GEMMs and the 512 MiB copy; rho* = a/b in bytes per FLOP.
   - flops_only, bytes_only: the two halves of the nominal rule.
   - cache_aware: dE = a_mm dF_mm + a_ew dF_ew + b_chip dB_logical + b_dram dB_dram + k dN_kernels, fitted on all ten kernels; with two ablations that drop the dispatch term and the DRAM term.
   - hardware_time_power: the cache-aware form fitted to time per call, times the net power of the calibration kernels.
   - energy_roofline (Choi et al. 2013): dE = a dF + b dB_dram + pi0 dT, with dT from the time model.
3. Every prediction, the predicted sign with its 95% interval, and every hybrid choice are written to predictions.json and its SHA-256 is recorded before the first confirmatory window.
4. Confirmatory blocks (8): block b uses seed b for initialisation and data; idle, three reference windows, then all 39 training cells in shuffled order, each with one unmeasured step and two windows of at least 5 s of complete steps.
5. Untimed afterwards: operating-system peak memory of one step in a fresh process, profiler FLOP counts, gradient equivalence, learning quality and the reconstruction-error sweep.

Measured outcome of a comparison: in each block, dE_b = e(policy) - e(store), e being net energy per step; 95% Student t interval over the eight blocks. Measured sign: +1 if the interval is above zero, -1 if below, 0 (ambiguous) otherwise. A predicted sign is defined the same way from the bootstrap interval of the prediction.

## Hypotheses and decision rules

- **H3, primary (the original hypothesis).** The sign of dE is predicted by the nominal rule. Among configurations with a decisive measured sign, a prediction counts as correct only if its predicted sign is decisive and equal; ambiguous predictions count as wrong. Agreement = correct / decisive. NOT_IDENTIFIABLE if fewer than 60% of the 24 configurations are decisive. SUPPORTED if agreement >= 0.8. REFUTED if the upper Wilson 95% bound is below 0.8. AMBIGUOUS otherwise. Balanced accuracy and the presence of both measured signs are reported; if only one sign occurs, the agreement does not show discrimination and the report says so.
- **H4, architecture dependence.** For each recomputation policy, the relative difference dE/E_store differs across the six shapes. Test: block-restricted permutation of the between-shape variance (10,000 permutations). SUPPORTED if p < 0.0125 (0.05 over four policies) for at least one policy; REFUTED if p > 0.05 for every policy; AMBIGUOUS otherwise.
- **H5, cache sensitivity.** The cache-aware model predicts dE with lower mean absolute error than the nominal model over C01 to C24. Test: difference of mean absolute errors with a 95% bootstrap interval over configurations. SUPPORTED if the interval is above zero, REFUTED if below, AMBIGUOUS otherwise.
- **H6, reversible reconstruction.** Reconstruction reduces the saved activations of every reversible shape by at least 50%, its measured energy per step exceeds store (interval above zero) on at least one shape, and its float32 reconstruction error is non-zero. SUPPORTED if all three hold; REFUTED if memory is not reduced by 50% or reconstruction costs less energy than store on every shape; AMBIGUOUS otherwise.
- **H7, strategy selection.** A hybrid that picks, per shape, the policy predicted cheapest among those whose saved activations fit a memory budget (8 MiB and 32 MiB), using the nominal ledger, is compared with the cheapest fixed policy that fits the budget on every shape of the family, by measured total energy (block-paired t interval). SUPPORTED if the hybrid uses less energy (interval below zero) for at least one family and budget; REFUTED if it uses more for every feasible case; AMBIGUOUS otherwise. The cache-aware hybrid and the measured-oracle choice are reported as references.

## Baselines

FLOPs only; bytes only; the nominal rule; the cache-aware model; time model x power; the energy roofline of Choi et al.; the GAI-001 ledger (its session is INVALID, so it is exploratory and fails the provenance check); measured runtime x net power (post hoc, labelled ESTIMATED); and a least-squares oracle fitted to the measured differences, in sample and leave-one-shape-out, as a reference only and never as a predictor.

## Pilot

An energy pilot (results/pilot-1, 18 November 2026) ran this protocol with two calibration and two confirmatory blocks and 4 s windows. It was valid (reference CV 0.054 and 0.022) and gave a ledger with rho* = 0.13 bytes per FLOP. With two blocks the t intervals have one degree of freedom, and only 11 of the 24 configurations had a decisive sign, so H3 would not have been identifiable. The pilot changed only precision: eight confirmatory blocks instead of five, and 5 s windows instead of 4 s. The models, configurations, counting conventions, hypotheses and thresholds were fixed before the pilot and are unchanged. The pilot also found that the analytic count included the input gradient of the first block, which autograd skips; the count was corrected so that the analytic matrix-product FLOPs equal the profiler's exactly for every policy. Pilot data are reported as pilot data and never pooled with the confirmatory session.

## Session validity

The coefficient of variation of the reference kernel's energy per call must be at most 0.10 in the calibration phase and in the confirmatory phase, and the median foreign load during measured windows at most 10 cores. Otherwise the session is INVALID_SESSION, every hypothesis is UNTESTED, and the data are kept and reported. Sensor validation failure stops the session before any window.

## Exclusion rules

No window, block or configuration is dropped after its outcome is seen. Failed runs are reported in RESULTS.md. If the calibration fit leaves a coefficient at zero, the model is used as fitted and the zero is reported.
<!-- FROZEN:END -->

## Amendments

None.
