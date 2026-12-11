# Exact full-corpus feasibility scan (Issue #321) — plan

Status: slice 1 (the exact sparse propagator) implemented and tested;
pipeline wiring, score conversion and calibration remain.

## Goal

For each incumbent, produce a full-corpus predicted Δscore for **every
eligible synapse cut and hidden-neuron ablation** in one pass over cached
activations, before the sampled screen. The full-corpus scorer remains the
only acceptor; the scan only proposes and ranks.

## Requirements checklist (from the issue)

- [ ] All eligible cuts get a predicted Δ within the normal run budget
      (no per-cut scorer calls).
- [ ] Calibration: predicted Δ vs scorer Δ agree to f32 accumulation noise
      (< 1e-7); larger gaps are bugs, never tolerated.
- [ ] Back-test against learnings cache (replay previously full-scored cuts).
- [ ] Coverage/`rate:`/`eta:` reporting reflects the scan.
- [ ] Unsupported structure fails the run loudly — no zero-derivative or
      other fallback.
- [x] Formula (error and score) taken from shared code, never copied —
      per-record MSE is `neat_core::loss::mse_record`, the scorer's own.

## Design (settled from recon)

1. Record-block activation cache of the incumbent (inputs + neurons in
   network order, via `CompiledNetwork::activate` + `activations()`), sized
   to the host. No such cache exists today — `ActivationStats` keeps only
   aggregates + ≤64 probe floats (stats.rs).
2. Cut model = what Ockham applies: on the removed edge, replace `x_i(r)`
   with the source neuron's sampled mean `μ_i` (`source_value`, stats.rs:758).
   Ordinary targets fold `w·μ` into the bias; aggregate targets drop the
   edge without a fold unless it was their last edge (Ockham #196) —
   `neat_core::prune_synapse`'s compensation rules.
3. Sparse exact propagation in topological order through only changed
   neurons (reverse adjacency): squash recompute with the scalar
   accumulation order, IF `condition_sum > 0.0` / MIN-MAX first-wins /
   MEAN, the four inline squashes, `apply_limit_range` clamp. Stops on an
   exact `0.0` delta. Any aggregate the propagator does not implement
   (deprecated HYPOT/HYPOTv2, or a future core addition) is a loud error.
4. Δerror per cut = mean over records of `mse_record` differences, f64.
5. Rayon-parallel across cuts within each block (shared immutable cache) —
   not yet built.
6. Feed cuts with predicted Δscore ≥ `--min-improvement` into the existing
   path: the scan output has a seat at `BundleMember.delta` /
   `SampledWinner.delta`; `evaluate_full` re-ranks and floors, so the scan
   never accepts.

## Pipeline wiring (from recon)

- Stage runs once per incumbent, as a guarded block between the replay
  stage end (run.rs:1797) and the `avoid`/`fill_batch` section
  (run.rs:1863), re-armed after every `apply_local_win` (which re-runs
  `ensure_activation_stats`, run.rs:3301). Budget-aware and timed on
  `clock` like `cohort_budget` (run.rs:2278).
- Coverage: no `estimated` state exists; add one (learnings.rs ScreenTry
  family + coverage.rs ScreenProgress), and reflect the scan in
  `Throughput` (`visit_rescan_hours`/`rate:`/`eta:`, throughput.rs).
- Config: field on `OckhamConfig` + clap flag + `ConfigReport`, following
  `group_cuts` (config.rs:115-119, main.rs:117-121).

## Open decisions

- Score conversion: the formula (`1 - error - complexityPenalty -
  versionPenalty`, complexity = hidden·growthCost + synapses·growthCost/10
  + squash·growthCost/100 + mean·growthCost·100) lives only in the
  `rust_scorer` lib crate, which Ockham does not depend on. Options: add
  the scorer lib as a git dependency, or export the formula from
  neat-core. The run's actual growthCost must also be calibrated (Ockham
  only carries unitless `growth_units`).
- Block size and memory model for the production corpus (23.2 GB).
- Invalidation policy after an accept (recompute vs cone overlap).
- Weight-share (proxy) candidates: slice 1 models pure mean substitution;
  cuts whose `PruneDetail` carries weight shares must be skipped, not
  mis-predicted.

## Slice 1 (done)

`ockham/src/feasibility.rs`: `ActivationBlock`, `Cut`/`Substitution`
(role-qualified synapse cuts + neuron ablations), `scan_cut` with
`ScanContext` reverse adjacency and per-record `propagate`, `CutDelta`
(mean ΔMSE + reach diagnostics). Six tests assert bit-exact agreement
with the pruned creature's own forward pass on IF / MIN / standard /
flip / untaken-branch / zero-delta cases, plus loud failures for an
unimplemented aggregate and a phantom edge.

