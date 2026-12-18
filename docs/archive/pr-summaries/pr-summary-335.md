# PR Summary — Issue #335

## Summary

Two capped rankings now pick their kept prefix by partition and sort only that
prefix: the neighbourhood proposals (`max_proposals`) and the individuals
`evaluate_full` sends to full scoring (`max_individuals`). Both go through one
new helper, `select::sort_capped_by` (`ockham/src/select.rs`). Its result is
identical to the old `sort_by` + `truncate`: the original position breaks
every tie, so equal keys keep their stable-sort order. The helper takes the
partial path only when all of these hold: the list has at least 64 items, the
cap keeps at most a quarter of it, the cap is at least 1, and no key is NaN.
Every other case runs the old sort unchanged.

Two sites lost the experiment and keep the existing behaviour:

- **Merge partners** (`signature::discover`, `max_partners`). In the benchmark's
  default-config fixtures no per-neuron list reached the 64-item threshold (the
  longest was 47), so the partial path could never run there.
- **The confirmed-winner pool** (`run::update_pool`, `MAX_CONFIRMED_POOL = 64`).
  The cap keeps nearly the whole pool, and forcing partial selection there was
  0.68–0.94x the speed of the full sort.

The pre-change implementation is kept as a differential oracle in
`ockham/tests/support/capped_rank_reference.rs`. Closes #335.

## Spec

### Intent and Rationale

- A capped ranking sorted every candidate only to keep the first few. Partition
  then prefix sort costs O(n + k log k) instead of O(n log n).
- The guard comes from measurement. A first prototype lost on short lists and
  on caps close to the list length (0.6–0.8x), so those cases keep the full
  sort.

### Essential Design Decisions

- **`PARTIAL_MIN_LEN = 64`, `PARTIAL_MAX_KEEP_FRACTION = 4`.** The first threshold
  was 48. At 48, the partner shape with caps 3 and 8 ran at 0.75–0.87x in two
  runs, so the threshold moved to 64.
- **Fallback when there is no total order.** `partial_cmp(..).unwrap_or(Equal)`
  is not a total order once a NaN is present, so any NaN key sends the list to
  the old `sort_by`. On the NaN fixtures, std's sort panics with its total-order
  check, and the old code panics the same way. The differential test requires
  the reference and the new code to panic together; this PR does not change
  that pre-existing behaviour.
- **Accepted loss.** For the proposal shape at exactly 64 items with cap 8,
  runs 5 and 6 measured 0.90x and 0.80x: about 0.4–0.6 µs, once per
  `propose_neighbourhoods` call, against a whole call of at least 2 ms. Caps 1,
  and every size from 512 up, are faster.
- **Allocation trade-off.** The partial path allocates one indexed copy of the
  list, so a call peaks about 20% higher than the sort's buffer: 196,608 B
  against 163,840 B at 4,096 items. The comparator closures at each site are
  unchanged.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@38ff9a56843a — since
  2026-12-17T23:21:47Z (issue opened). The worker's check was **unverified**
  because the issue names files without their directory. I checked it here:
  `gh api "repos/stSoftwareAU/NEAT-AI-Ockham/commits?sha=Develop&since=2026-12-17T23:21:47Z&path=<file>"`
  returned no commits for `ockham/src/signature.rs`, `neighbourhood.rs`,
  `promote.rs`, `run.rs` or `INTENT.md`. Classification: **actionable**.
- The worker took a periodic `WIP checkpoint` commit (`5634239`) partway
  through. It is part of this branch's history.
- Timings come from a shared, parallel VM and are indicative only. The VM had
  9 vCPUs, aarch64 (CPU model not exposed), 15 GiB RAM and Linux 6.18.15. The
  toolchain was `rustc 1.99.1 (58cf8f9c3 2026-10-13)` and `cargo 1.99.1`.

## Evidence

This is a performance change. The deterministic evidence is that the
differential tests prove the output is unchanged, and that the benchmark's
allocation counts are deterministic.

Command: `cargo run --release --example capped_rank_bench`. It interleaves the
reference and the new code on identical clones, 15–200 samples per case, and
checks they agree before timing. Each case prints median, min, max, stddev and
one-call allocations / bytes / peak. The example only prints; it asserts no
timing.

Speed-up (reference median / new median) for the shipped shapes, from the two
final runs (run 5 / run 6):

| shape (site) | n | cap 1 | cap 8 | cap 64 |
| --- | --- | --- | --- | --- |
| proposal (neighbourhood) | 64 | 1.25x / 1.24x | 0.90x / 0.80x | full sort |
| proposal | 512 | 1.37x / 1.24x | 1.19x / 1.10x | 1.22x / 1.28x |
| proposal | 4096 | 1.80x / 1.55x | 1.16x / 1.32x | 1.08x / 1.13x |
| proposal | 32768 | 1.66x / 1.66x | 1.10x / 1.33x | 1.33x / 1.16x |
| winner (promote) | 64 | 1.53x / 1.70x | 1.28x / 1.42x | full sort |
| winner | 512 | 2.48x / 2.62x | 1.98x / 2.08x | 1.67x / 1.72x |
| winner | 4096 | 2.36x / 2.59x | 1.68x / 1.85x | 1.66x / 1.70x |
| winner | 32768 | 4.37x / 3.86x | 2.00x / 2.19x | 1.98x / 1.97x |

Lists shorter than 64, uncapped runs (`cap=none`) and caps above a quarter of
the list run the same full sort on both sides. They read 0.8–1.2x, which is the
noise floor of sub-10 µs medians.

The partner shape (2.06x / 2.13x at n=4096, cap 8) is measured too, but it
is not shipped (see Summary).

**Pool site, not shipped.** This times the shipped partial step forced past the
guard:

```text
pool n=65  cap=64: 0.68x / 0.69x
pool n=72  cap=64: 0.76x / 0.86x
pool n=96  cap=64: 0.94x / 1.06x
```

**Enclosing workloads, measured separately** (run 5 / run 6). The ranking
step's share is measured against the whole call. A sweep reaches these rankings
only through these calls, so the sweep's end-to-end saving is at most the saving
shown:

```text
propose_neighbourhoods, 200 chains, max_proposals 8:
  whole call 2199.83 / 2296.25 us, 16588 allocs, 734034 B peak
  ranking step 1.80x / 1.75x, share 0.30% / 0.34%, saving 5.3 / 5.9 us
propose_neighbourhoods, 2000 chains, max_proposals 8:
  whole call 167805 / 155767 us, 164247 allocs, 6884778 B peak
  ranking step 1.64x / 1.10x, share 0.10% / 0.10%, saving 103 / 16 us
evaluate_full, 200 sampled winners, max_individuals 8 (stub scorer):
  whole call 340987 / 334071 us, 1740083 B peak
  ranking step 1.81x / 2.03x, share 0.002%, saving 3.2 / 3.0 us
signature::discover (stays on the full sort): 200 and 1000 neurons,
  longest partner list 11 and 47, lists of 64 or more: 0
```

The end-to-end impact is therefore small: at most 0.3% of a neighbourhood
proposal and about 0.002% of a full-scoring cohort. With a real scorer that
cohort costs more, so the share is lower still. The ranking itself is 1.1–4.4x
faster wherever the guard lets the partial path run, and no shipped case
regresses beyond the sub-microsecond loss recorded above.

```mermaid
flowchart LR
    L[ranked list, cap] --> G{len >= 64 and 1 <= cap <= len/4 and no NaN key?}
    G -- yes --> P[enumerate, select_nth_unstable_by cap-1, truncate, sort_unstable_by with ordinal tie-break]
    G -- no --> F[sort_by then truncate, the pre-change path]
    P --> R[same ordered prefix]
    F --> R
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code — evidence: `ockham/tests/capped_rank_differential.rs::proposal_results_match_the_reference`, `::winner_results_match_the_reference`, `::partner_results_match_the_reference`, `::a_long_list_capped_to_three_matches_the_reference`; `ockham/src/neighbourhood.rs::a_capped_proposal_list_is_the_prefix_of_the_full_ranking`; `ockham/src/promote.rs::a_capped_individual_list_is_the_prefix_of_the_full_ranking`, `::equal_deltas_under_a_cap_keep_the_smallest_uuids_in_order`; full suite via `./quality.sh` — reviewer: partial — reason: the reviewer saw the diff before the review fixes. Since then the promotion test compares bundle composition and the accepted winner unconditionally under `ManualClock`. The site tests compare the partial path with the pre-change `sort_by` + `truncate` path the helper keeps as its fallback. Missing, zero, one, full and oversized caps, ties, repeated keys and NaN are covered against the oracle in `tests/support`, by bit pattern and original ordinal. Worker count and backend have no counterpart in these code paths.
- **met** — Add a reproducible release-mode Rust benchmark using synthetic fixtures — evidence: `ockham/examples/capped_rank_bench.rs` (`cargo run --release --example capped_rank_bench`); results under Evidence — reviewer: partial — reason: since the review, the enclosing-workload lines report allocations and peak memory, and the bench calls the shipped partial step rather than a copy of it. The end-to-end sweep impact is bounded by the measured ranking-step saving inside each enclosing call (at most 0.34%); a full `run` with a real scorer was not timed. The enclosing "before" is derived from the measured ranking-step difference, not timed as a separate build.
- **met** — Include the evidence in the PR. Only retain changes with a reproducible benefit and no material regression on representative workloads — evidence: Evidence section; `ockham/src/signature.rs` unchanged from `origin/Develop`; `ockham/src/run.rs` unchanged — reviewer: partial — reason: the reviewer flagged that the signature site had no demonstrated benefit; it was reverted. The pool site was never changed. Both losses are recorded above, and the PR evidence is in this summary.
- **unrequested** — README paragraph and layout-tree entry for `select.rs` — reviewer: unrequested — reason: `ockham/tests/readme_contract.rs` requires every source file in the layout, and the paragraph documents which capped rankings changed.
- **unrequested** — `PARTIAL_MIN_LEN`, `PARTIAL_MAX_KEEP_FRACTION` and `sort_prefix_by_partition` are `pub` in `ockham/src/select.rs` — reviewer: unrequested — reason: production code reads all three. Tests use the constants as positive controls, and the bench calls the partial step instead of copying it.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`. The reviewer used `CONTRIBUTING.md`,
`README.md` and the fleet standards.

- **violation** — DRY, one owner per rule: the bench hand-copied the shipped partial path as `forced_partial` — evidence: `ockham/examples/capped_rank_bench.rs:303` — reason: fixed in this diff. `select.rs` now owns `sort_prefix_by_partition`, `sort_capped_by` calls it, and the bench's `forced_partial` is a thin wrapper over it.
- **clean** — Checked and found compliant:
  - Extending existing `use` statements (review-enforced): each site gains one new `use crate::select::sort_capped_by;` with no duplicate import.
  - Australian English.
  - Tests call real code and assert full results, with no source greps or presence-only assertions.
  - No wall-clock thresholds: the bench only prints, and `full_ms` is compared under `ManualClock`.
  - Nothing in production exists only for a test.
  - Docs match the guard in `select.rs`.
  - No named test is absent.
  - No workflow changes.
  - No existing test's expected value changed: every test hunk is an addition.

## Test Plan

- Added `ockham/tests/capped_rank_differential.rs`: fixed-seed differential of `select::sort_capped_by` against `reference_sort_capped` for all three comparator shapes.
  - Caps: None, 0, 1, the quarter boundary and one past it, full, and oversized.
  - Lengths: 0, 1, 2, 47, 48, 63, 64, 65, 200, 1000.
  - Key modes: tiny key sets with repeated tie-break strings, signed zeros, ±infinity, and NaN (both sides must panic together).
  - Results are compared field by field, f64 by bit pattern, plus the original ordinal `tag`.
- Added `ockham/tests/support/capped_rank_reference.rs`: the pre-change sort + truncate and the site comparators, shared by the test and the bench.
- Added `ockham/src/neighbourhood.rs::a_capped_proposal_list_is_the_prefix_of_the_full_ranking`: 65 disjoint chains, so the list is at least `PARTIAL_MIN_LEN` (asserted as a positive control). Caps 1, 8 and 12 against the uncapped full-sort run, field by field.
- Added `ockham/src/promote.rs::a_capped_individual_list_is_the_prefix_of_the_full_ranking`: 65 winners with mixed and tied deltas, `ManualClock`, caps 1, 3 and 12.
  - Compares individuals (uuids, kind, delta and score bits) with the uncapped prefix.
  - Compares bundles and groups field by field; they are identical whatever the cap.
  - Compares the accepted winner unconditionally.
- Added `ockham/src/promote.rs::equal_deltas_under_a_cap_keep_the_smallest_uuids_in_order`: an independent literal expectation (the sorted uuids) on the partial path.
- Targeted runs on the final code: `cargo test -p neat_ai_ockham --test capped_rank_differential` (4 passed), `--lib neighbourhood::` (18 passed), `--lib promote::` (39 passed), `--lib signature::` (15 passed), `--test readme_contract` (10 passed).
- `./quality.sh < /dev/null` on the final code commit: exit 0, "All quality checks passed!", 1,113 tests passed, 0 failed.

## Not done / remaining risk

- No full `run` sweep with a real scorer was timed. The end-to-end figure is the bound derived above.
- Timings are from a shared VM and are indicative only. A quiet-machine comparison was not run.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
