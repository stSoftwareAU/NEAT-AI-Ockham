# Handover — issue #321

`vibe-handover version=1`

This note was written while the implementation is still in flight, so any host
and tooling can pick the work up from the branch `issue-321-exact-feasibility-scan`.

## The two-repo dependency

This Ockham branch builds against `neat_core::score`, the shared home of the
scorer's `score = 1 - error - complexityPenalty - versionPenalty` formula.
NEAT-AI-core PR #931 (`score-formula-shared-home`) is **merged onto Develop**,
but its version bump landed on 0.31.12 — a tag another PR (#932) had already
cut — so no release carries the module. The remaining steps:

1. Release NEAT-AI-core **v0.31.13**: a bump-only commit is prepared locally
   in the core checkout (`branch chore/bump-version-for-score-release`, not
   yet pushed). Merging it triggers core's release workflow for v0.31.13.
2. In this branch, remove the temporary `[patch."https://github.com/stSoftwareAU/NEAT-AI-core"]`
   block at the bottom of the **workspace-root** `Cargo.toml`, then run
   `scripts/family-pins.sh` from the repo root so the `ockham/Cargo.toml`
   neat-core pin and `Cargo.lock` move to `v0.31.13`.
3. `cargo update -p neat-core` if the lock does not follow, then run the full
   `quality.sh` gate again and open the Ockham PR.

Until the release exists, CI on this branch cannot build: do not open the
Ockham PR before step 2.

## What was built

- `ockham/src/scan.rs` — the exact feasibility-scan engine (Issue #321):
  compiled forward-pass view, per-cut models of the applied transforms (core
  prune fold/drop, constant substitution, identity collapse), block-cached
  activations, exact sparse delta propagation (ordinary squashes, IF, MIN/MAX),
  MSE/RMSE Δerror, Δscore under `neat_core::score` with the growth cost
  inferred from the baseline, scan cache, back-test and calibration helpers.
- `run.rs` — the scan stage runs once per incumbent (after replay, before
  batch fill), files `estimated` coverage, proposes predictions ≥
  `--min-improvement` straight to full scoring best-first, calibrates against
  the scorer's verdict into `scan-calibration.jsonl`, and reports the scan in
  the journal, the funnel and the `rate:`/`scan:` lines.
- Flags `--scan` (default on) and `--scan-block-records` (default 8192).
- Docs: README ("Exact feasibility scan" section + pipeline diagram + layout),
  `docs/grq-integration.md` (flag note + coverage.txt/coverage.json contract).

## What still needs an owner step

The production calibration and back-test numbers can only be measured against
the private corpus on a GRQ host — the acceptance criteria that say "one run
produces a full-corpus predicted Δ for all eligible synapses and hidden
neurons within the 45-minute budget" and "predicted Δ agrees with scorer Δ to
well under 1e-7". The `scan-calibration.jsonl` rows, the `scan:` log lines and
the journal `scan` record are the surfaces to read. The scan's `rate:` line
reports the one-pass rate; if a scan on the production host is too slow for
the budget, `--scan-block-records` (working set) is the first knob, and
`--scan=false` is the escape hatch to the old path.
