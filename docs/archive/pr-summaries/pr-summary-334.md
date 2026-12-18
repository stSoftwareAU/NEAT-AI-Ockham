# PR Summary — Issue #334

## Summary

`Sweep::prefer` used to rescan the unvisited tail and `Vec::remove` once per
preference, which cost O(n·p). It now has two paths, and both produce exactly
the same permutation as before:

- **Lists of up to 16 preferences** are applied in place with no heap
  allocation. Each preference finds its first untaken match, then one backward
  compaction shifts the untaken tail and writes the matches back at the cursor
  in prefer-list order. This is O(p·n) comparisons and O(n) moves.
- **Longer lists** build a slot lookup (`PreferSlots`: a map from each uuid to
  its first slot, plus a chain to its later slots). They then take one
  `extract_if` pass over the tail and one `splice`, expected O(n + p).

Neither path uses `swap_remove`. The visited prefix, the prefer-list order and
the order of the unmatched tail are all kept. The pre-change implementation is
kept as a differential oracle and benchmark baseline in
`ockham/tests/support/prefer_reference.rs`. Closes #334.

## Spec

### Intent and Rationale

- The prior-corpus hint (`prefer_prior_corpus` in `ockham/src/run.rs`) can name
  thousands of uuids. With the old O(n·p) path, `prefer` alone took about 0.7 s
  of the reorder at 99K visits. It now takes about 3.5 ms.
- Most callers pass one preference (`ockham/src/promote.rs`). The first one-pass
  draft was 0.57–0.77x the old speed there, so short lists got their own
  allocation-free path rather than paying for a hash map.

### Essential Design Decisions

- `LINEAR_PREFER_MAX = 16` was chosen from the benchmark, not by guesswork. Up
  to 16, the in-place path is at or above parity at every size of 1K visits or
  more. Above 16, the hashed path wins from 1K visits up.
- The in-place path finds every match before moving anything, then compacts
  once. A rotate per hit made hits near the end of the tail 0.77–0.85x the old
  speed, because each rotate shifted almost the whole tail.
- A repeated uuid takes its next untaken occurrence on both paths: the hashed
  path through the per-uuid slot chain, the in-place path by skipping indices
  already taken. This matches the old `remove`-then-rescan behaviour, including
  for an `order` that holds duplicate entries.
- **Accepted loss.** At 100 visits, 17–64 preferences take 1–1.6 µs longer than
  before: 0.60–0.72x, from the hash map's fixed cost. It happens once per
  sweep, and it reverses from 1K visits up.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@cecf08073dce — since
  2026-12-17T23:21:46Z (issue opened) — 0 overlapping, 0 cited by an owner,
  0 delivered by this issue. Classification: **actionable**.
- The defined `spec-reviewer` and `standards-reviewer` agents failed on a model
  rate limit: `You've reached your Fable limit … (error type rate_limit, HTTP 429)`.
  General-purpose reviewers ran the same briefs, on the same diff, instead.
- Timings come from a shared, parallel VM and are indicative only. The VM had
  9 vCPUs (CPU model not exposed), 15 GiB RAM, and Linux 6.18.15. The toolchain
  was `rustc 1.99.1 (58cf8f9c3 2026-10-13)` and `cargo 1.99.1`.

## Evidence

This is a performance change with deterministic evidence: the differential
tests prove the output is unchanged. The benchmark's allocation counts are
deterministic too. Every in-place shape makes **0 allocations** per call, where
the old code made 2–4 and allocated a copy of the whole tail (2.4 MB at 100K
visits).

Command: `cargo run --release --example sweep_prefer_bench`. It runs the old
and new implementations interleaved from identical clones, with 15 to 200
samples per case, and checks they agree before timing.

Speed-up, as reference median / new median, from the final run:

| preferences | 100 visits | 1K | 10K | 100K |
| --- | --- | --- | --- | --- |
| 1 hit | 0.83x* | 31.76x | 6.14x | 4.52x |
| 2 hits | 1.25x | 1.20x | 1.65x | 3.64x |
| 4 hits | 1.00x | 1.15x | 1.73x | 1.52x |
| 8 hits | 0.95x | 1.10x | 1.37x | 1.09x |
| 12 hits | 1.10x | 1.14x | 1.48x | 1.19x |
| 16 hits | 1.04x | 1.17x | 1.31x | 1.13x |
| 17 hits | 0.60x | 1.12x | 1.33x | 1.68x |
| 32 hits | 0.68x | 1.66x | 2.35x | 3.03x |
| 64 hits | 0.72x | 2.77x | 4.05x | 5.95x |
| 16 hits near tail end | 0.92x | 1.00x | 0.99x | 1.00x |
| n/10 hits | 1.06x | 2.81x | 40.39x | 486.61x |
| n/10 misses | 1.00x | 1.24x | 18.43x | 159.49x |
| mixed n/10 | 1.06x | 3.96x | 40.40x | 513.36x |

\* Both medians are 0.2 µs, which is the timer's resolution. The 0-preference
rows are skipped for the same reason: both return at once.

The table shows the same pattern in each of three full benchmark runs on the
final two-path design, which were taken as the shape list grew.

Representative rows from the final run:

```text
[ 100000 visits] 1 hits: moved 1, reps 200
  reference  median        424.5 us  min        406.6 us  max        546.8 us  stddev       44.4 us
  new        median        102.3 us  min        100.0 us  max        123.9 us  stddev        3.5 us
  one call   reference 2 allocs, 2400096 B allocated, 2400096 B peak over baseline | new 0 allocs, 0 B allocated, 0 B peak over baseline
[ 100000 visits] 10000 hits (n/10): moved 10000, reps 15
  reference  median    1103805.6 us  min    1095448.2 us  max    1329358.5 us  stddev    67053.6 us
  new        median       2302.9 us  min       2205.2 us  max       2509.1 us  stddev       94.5 us
  one call   reference 14 allocs, 3186336 B allocated, 2793216 B peak over baseline | new 42 allocs, 2564392 B allocated, 1253896 B peak over baseline
```

The enclosing workload is measured separately. It is a complete prior-corpus
reorder over 99K visits: `prior_corpus_priority`, then `prefer`, then
`prefer_unchecked`.

```text
visits 99000, prior records 14143, priority list 11315, moved 11315, reps 5
  reference  median     835162.0 us  min     774778.5 us  max     867004.9 us  stddev    41136.6 us
  new        median      92089.7 us  min      81743.9 us  max     121843.8 us  stddev    18563.3 us
  speed-up   9.07x (whole workload, reference median / new median)
  prefer alone  reference median 732086.3 us
  prefer alone  new median 3494.7 us
  priority build alone (shared by both): median 45500.3 us
  one run    reference 540416 allocs, 75078075 B allocated, 23954590 B peak over baseline
  one run    new 540444 allocs, 74522211 B allocated, 23954590 B peak over baseline
```

Peak memory is the same for both. It appears to come from the shared priority
build; this was not checked separately.

```mermaid
flowchart LR
    P["prefer(uuids)"] --> E{"tail empty or<br/>no uuids?"}
    E -->|yes| Z["return 0"]
    E -->|no| S{"len ≤ 16?"}
    S -->|yes| I["in place: find each first untaken match,<br/>one compaction, no allocation"]
    S -->|no| H["PreferSlots lookup →<br/>one extract_if pass → splice"]
    I --> R["prefix | hits in prefer order | untouched tail order"]
    H --> R
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code — evidence: `ockham/tests/sweep_prefer_differential.rs` (13 tests against `ockham/tests/support/prefer_reference.rs`) — reviewer: met — reason: the reviewer noted that floats are compared through `Debug` strings, not `to_bits()`. `Debug` tells apart every non-NaN f64 bit pattern, including -0.0, and the fixtures hold no NaN. `prefer` returns no errors and has no worker or backend parameter, so those clauses do not apply.
  - Each case compares the moved count and the whole `Sweep` through `PartialEq`: order permutation, `next` cursor, `permutation_identity`, `seed`, `ordering`, `unchecked_first`, `old_corpus_first` and `synapse_visits_deferred`. It then walks both sweeps through `prefer_unchecked` and three `fill_batch` rounds.
  - The cases cover missing, repeated and already-visited uuids; neuron and synapse keys; empty and exhausted sweeps; repeated calls; hits at the tail end; both sides of the 16/17 cutoff; duplicate `order` entries; and a 48-seed random differential.
  - Prior-corpus prioritisation goes through the real `prior_corpus_priority`, both under 16 entries and above.
- **met** — Add a reproducible release-mode Rust benchmark using synthetic fixtures — evidence: `ockham/examples/sweep_prefer_bench.rs`; the output is under Evidence — reviewer: partial — reason: commit 1bd6bd1 and the commit after it fixed every gap the reviewer named.
  - The toolchain line no longer names the minimum Rust version as the compiler that ran.
  - Shapes 17 and 32 were added at the cutoff.
  - The workload now times `prefer` alone.
  - The workload now reports its allocations and peak memory.
- **met** — Include the evidence in the PR. Only retain changes with a reproducible benefit and no material regression on representative workloads — evidence: the Evidence section above. The `promote.rs` single-hint calls are faster at every size of 1K visits or more, and run with no allocation. The prior-corpus reorder is 9.07x faster. The only losses are 1–1.6 µs at 100 visits for 17–64 hints, recorded under Essential Design Decisions. The change is Rust only, and `prefer`'s signature and behaviour are unchanged — reviewer: missing — reason: the reviewer judged the diff before this summary existed, and said it was "missing for now, as expected". It listed what the summary must contain, and this summary carries each item.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — The reviewer checked against the VibeCoder `CODING-STANDARDS.md`, fetched with `gh api`, together with `CONTRIBUTING.md` and the README:
  - The correctness of both `prefer` paths, traced by hand: no underflow, the prefix and tail order are kept, there is no `swap_remove`, and repeated uuids take their next slot.
  - The oracle is kept in test and benchmark code only.
  - No existing test is edited or removed.
  - There are no dummy or "how" tests, and the hand-worked literal results do not depend on either implementation.
  - Nothing exists only for a test to read.
  - The `SIMPLE-ON-PURPOSE` line is in the right format.
  - The benchmark is on demand, with no wall-clock thresholds.
  - The README docs change and the fail-loud agreement checks are in place.
  - Australian English is used throughout.
  - No `violation` entries.
- **clean** — Optional notes the reviewer raised:
  - The benchmark's toolchain line was misleading. It was fixed in 1bd6bd1.
  - The splitmix `Rng` helper is repeated in the test and the benchmark, because the crate's `SplitMix64` is `pub(crate)`.
  - The NaN payload limit of `Debug` float comparison, covered under Acceptance Criteria.

## Test Plan

- **Added `ockham/tests/sweep_prefer_differential.rs`** (13 tests) and the oracle `ockham/tests/support/prefer_reference.rs`.
  - These tests check that nothing changed, so by design they also pass on the base code.
  - To show the tests can fail, the new paths were deliberately broken during development, one at a time, and the suite went red each time. The breaks were: the front block reversed (9 of 10 tests red), `rotate_left` in place of `rotate_right` on the earlier in-place design (8 of 10 red), and the compaction's hole skip removed (red). Each break was then reverted.
  - `hand_worked_orders_match_the_documented_result` asserts literal expected orders, independent of both implementations.
- **Added `ockham/examples/sweep_prefer_bench.rs`**: the release benchmark. It asserts nothing about timing.
- **No existing `prefer` test was edited.** The existing `prefer` unit tests in `ockham/src/sweep.rs` are unchanged and pass.
- **CI fix (Auto-increment Version):** that job moves the neat-core pin to core's latest release (v0.43.0 → v0.46.10, committed here) and runs the workspace tests. Core (#909) now refuses a bypass whose product is exactly zero instead of emitting it, so two Issue #304 tests in `ockham/src/collapse.rs` were stale. `zero_bypass_products_are_pruned_not_emitted` became `zero_bypass_products_are_refused_not_emitted`, asserting the refusal for all four zero shapes plus a non-zero positive control. `an_outputs_structural_inbound_zero_is_kept` now uses a pre-existing structural zero edge. The comment above the zero prune was updated to match. The sweep code is untouched.
- **Runs:**
  - `cargo test -p neat_ai_ockham --test sweep_prefer_differential`: 13 passed.
  - `--lib sweep::`, `--lib promote::` and `--lib run::`: all passed.
  - `./quality.sh < /dev/null` on 1bd6bd1: passed (`All quality checks passed!`). The stages were shellcheck, script tests, codespell, fmt, clippy, the full `cargo test --workspace` and the docs build.
  - The only later commit touches just the benchmark example. On it, codespell, `cargo fmt --check` and clippy with `--all-targets` passed.

## Not done or not checked

- The CPU model is not exposed by the VM, so the hardware is given as vCPU count and RAM only.
- No quiet-machine timing comparison was run. Owner step: re-run `cargo run --release --example sweep_prefer_bench` on a quiet machine if absolute timings are wanted. The deterministic evidence (identical output, 0 allocations on the short-list path) does not depend on it.
- The splitmix `Rng` helper was left duplicated in the test and the benchmark rather than exporting the crate's `pub(crate)` `SplitMix64`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
