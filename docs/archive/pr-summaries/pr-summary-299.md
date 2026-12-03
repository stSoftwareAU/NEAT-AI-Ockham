# PR summary — Issue #299

## Summary

Ran `sweep_fill_bench` on the pre-PR base `a922aa8` and the merged migration `014dc51` (PR #298), on the same host, toolchain and configuration. The results and a reproducible recipe are in `docs/experiments/sweep-substitution-cleanup-v1.md`. The comparison measured a **material regression on constant-substitution visits**: 238–294 ms per visit after the migration against 162–173 ms before, 38–82% slower. Ablation visits showed no difference outside the noise. The regression is stated and accepted rather than reduced; the trade-off is written out in the experiment doc. `docs/archive/pr-summaries/pr-summary-295.md` no longer says that no collapse or substitution bench exists. Docs only; no code or test changes. Closes #299.

## Spec

### Intent and Rationale

- #298 replaced Ockham's local dead-source cascade with core's whole-creature `cleanup_creature_with`, so a substitution visit now pays a whole-creature cleanup. The issue asked for that cost to be measured on the committed workload, not inferred.
- The committed bench prints one figure for the whole batch, and its own between-round spread on the base (98–202 ms/visit) was wider than the gap. To isolate substitution visits, an uncommitted probe times each visit and groups it by `CandidateKind`. That probe gives the headline figure, and its source and output are in the doc.

### Essential Design Decisions

- **Accepted, not reduced.** The issue allows either. Keeping core as the single owner of cleanup was the point of #295, and a fix that brings back an Ockham-local cascade would undo that. The doc says any reduction belongs in core, for example a cleanup bounded to the neurons a rewrite touched.
- The probe is published in the doc rather than committed as a second example, so the committed bench stays byte-identical across both revisions and this PR changes no code.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@f284cb0731c7 — since 2026-12-01T11:47:05Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The two revisions differ only in `ockham/src/{ablation,collapse,merge,stats,substitute}.rs`, docs and the crate version (`diff -rq` of the two `git archive` trees). Both pin neat-core `v0.27.2` (`d80aa363`), and `sweep_fill_bench.rs` is identical in both.
- On this fixture all 320 hub-fed visits are `Constant` (substitution) and all 80 output-fed visits are `Ablation`, on both revisions. Every visit proposed a candidate.
- The host was shared and busy: 7 CPUs, 1-minute load average 1.8–7.4. Both binaries were built before any run, and no build overlapped a measurement.

## Evidence

Performance evidence: indicative timings only, taken on a shared, parallel host. They gate nothing, and no end-to-end or authoritative-scorer speed is inferred from them.

| Measure | Base `a922aa8` | Merged `014dc51` |
| --- | --- | --- |
| `sweep_fill_bench`, ms/visit (3 alternating rounds) | 201.97, 98.50, 181.24 | 222.28, 154.06, 190.93 |
| Probe, `Constant` visits (×320), ms/visit (2 alternating rounds) | 161.50, 173.24 | 294.23, 238.39 |
| Probe, `Ablation` visits (×80), ms/visit (2 alternating rounds) | 104.90, 118.93 | 120.76, 109.08 |

```mermaid
flowchart LR
    V["substitution visit"] --> R["Ockham rewrite: neuron → constant"]
    R -->|"a922aa8"| L["local dead-source cascade"]
    R -->|"014dc51"| C["core cleanup_creature_with<br/>(whole creature)"]
    C --> X["+65–133 ms/visit on 7,041 neurons"]
```

Owner step: repeat both benches on a quiet machine, several rounds each, to pin down the size of the regression.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Run `cargo run --release --example sweep_fill_bench` for pre-PR base `a922aa8f66390070e274dfc881255f61a0bad281` and the merged revision, on the same host/toolchain/configuration. Record exact revisions, inputs/visit count, raw output, ms per visit and contention limits; avoid build overlap during measurements. — evidence: `docs/experiments/sweep-substitution-cleanup-v1.md` (Revisions, Configuration, Committed bench, Per-kind breakdown, Contention limits) — reviewer: partial — reason: the reviewer found raw output given only for round 1 and none for the probe. Commit e0de69e added the captured raw output for rounds 2–3 and for every probe run. It also says rounds 2–3 were captured through `grep`, so their identical first line was not kept. The benches were run as built `--release --locked` binaries, which is equivalent to `cargo run --release` without a build inside the timed process.
- **met** — Correct the no-substitution-benchmark statement in the committed PR summary and publish a reproducible comparison. — evidence: `docs/archive/pr-summaries/pr-summary-295.md` (Test Plan, last bullet); the Reproduce section of `docs/experiments/sweep-substitution-cleanup-v1.md` — reviewer: met
- **met** — If a material regression is measured, reduce it in the canonical implementation or state the measured regression and acceptance tradeoff plainly. Do not infer an end-to-end authoritative scorer speedup from a model. — evidence: the Verdict and Trade-off sections of `docs/experiments/sweep-substitution-cleanup-v1.md` — reviewer: met
- **met** — Retain core ownership of cleanup and existing behavioral tests/tolerances. Run required quality checks for any resulting changes. — evidence: the diff touches no source or test file; `./quality.sh < /dev/null` passed on the head (see Test Plan) — reviewer: partial — reason: the reviewer met the first half but saw no record of quality checks run. `./quality.sh` was run after the reviewer saw the diff and printed "All quality checks passed!".
- **unrequested** — the Owner step asking for a quiet-machine rerun — reviewer: unrequested — reason: the repository's performance workflow records a comparison that needs a quiet machine as an owner step; this one changes no behaviour.
- **unrequested** — the per-kind probe published in the doc — reviewer: unrequested — reason: it is the only way to separate the substitution visits the issue asks about from the bench's mixed batch figure; it is not committed as code.

## Test Plan

- No code or tests changed. No test reads the new doc.
- `./quality.sh < /dev/null` passed on head `e0de69e`, before this summary was added ("All quality checks passed!"), including `markdownlint-cli2` (0 issues) and codespell (no typos).
- Bench runs: see Evidence and the experiment doc. The binaries were built in throwaway `git archive` trees under `/tmp`, which were deleted after the run.
- Standards review: the `standards-reviewer` sub-agent found no `CODING-STANDARDS.md` in this repository and reported no violations. That is an unreviewed standards pass, not a clean one, so no Standards Review block is included.
- Not done: no profiling inside a visit, so the extra cost is attributed to the cleanup change by elimination, as the only code that differs on that path. No quiet-machine run was made. The regression is not reduced.
