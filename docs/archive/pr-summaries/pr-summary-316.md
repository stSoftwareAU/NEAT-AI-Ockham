# Corpus-seeded sweep order with lifetime-age exploration (#316)

## Summary

When `--seed` is not given, the sweep seed now comes from the training-corpus
identity. Every run over one corpus walks the same order on any host, and a new
corpus scrambles it. An explicit `--seed` still overrides. Hidden neurons in the
random control order, and the synapse visits outside the #308 ranked prefix, are
no longer shuffled. Each is ordered by `explore_key(seed, visit key)`, a
domain-separated SHA-256 over the seed and the visit's own key. The order
therefore ignores how the creature file lists neurons and synapses, and a
rebuild after an accept or a restart keeps the same seed.

With unchecked-first on, which is the default with `--learnings-dir`, the
unchecked block takes turns between two streams:

- the **priority** stream: the strategy order, with the ranked edges at the head
  of the synapse half and old-corpus wins at its front;
- the **age** stream: visits never seen in any epoch first, then the longest
  unvisited across every epoch, read from the existing shared screen history.

The age stream holds half the slots, so neither the ranked prefix nor old-corpus
wins can take the whole budget. Replay now yields one sweep batch between
passes, so a long list of ranked-edge wins replayed one per pass cannot use up
a chunk. Scoring, screening thresholds and acceptance are unchanged.

Closes #316.

## Spec

### Intent and Rationale

- Ockham runs in short chunks and the corpus changes before a full sweep ends. A per-run random seed plus a fixed ranked prefix and old-win priority meant each new epoch re-screened the same early candidates (GRQ-sampler evidence in the issue: 0 complete passes in 34 epochs).
- The corpus-derived seed and per-key SHA-256 explore keys give each corpus one order and a new corpus a new one. No cursor or new store is involved: the only history read is the screen log the run already loads (`latest_screen_by_uuid`).
- Taking turns between a priority stream and an age stream (`ordering::blend` at quota 0.5, priority first) reuses the blend the strategies already use, and needs no new flag.

### Essential Design Decisions

- The seed's single owner is `ordering::exploration_seed(corpus identity)`, and `ordering::explore_key(seed, key)` is the single owner of the exploration rank. `random_order`, the unranked tail of `synapse_order`, and the tie-break of `Sweep::prefer_unchecked`'s age stream all call `explore_key`. `draw_seed` is removed, along with its `lib.rs` re-export, because nothing uses it any more.
- Some orders do not move when topology changes:
  - each explore-key-ordered list (the random hidden order, the unranked synapse keys, the age stream's ties): adding or removing an unrelated visit never moves the others in it;
  - the whole walk, under a change in how the file lists neurons and synapses.

  The parts of the walk that mix lists are the priority layer: the neuron/synapse interleave rate, the ranked prefix, and the turns between priority and age. Those follow the counts, so a topology edit can shift one list's visits against another's. The issue's "For unchanged priority" qualifier is read as covering this, and the README says so.
- History from older epochs is scheduling evidence only. `lifetime_last_seen` sorts the age stream and nothing else. Block A/B membership, coverage counts, known failures and acceptance still read the current epoch alone. With no readable history the age stream is plain explore-key order.
- `prefer_prior_corpus` now runs before `prefer_unchecked`, so old-corpus wins lead the priority stream instead of the whole tail. The bound on the ranked prefix and on old wins lives in the unchecked-first layer, which is on whenever a learnings cache exists. Without a cache there is no history across runs to starve. The replay throttle (`replay_waits`) applies with or without a cache, to every replay pass.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@cff7e18b0a33 — since 2026-12-09T11:05:00Z (issue opened) — the worker's check was unverified, so it was redone here with `gh api …/commits?sha=Develop&since=2026-12-09T11:05:00Z&path=…`. `ockham/src/ordering.rs`, `ockham/src/sweep.rs` and `INTENT.md` have no commits since then. `ockham/src/run.rs` has one: cff7e18 (#318, Issue #317, lifetime coverage reporting), which only reports and does not reorder. Classification: **actionable**.
- The README sentence that called a corpus-seeded policy "Issue #316 and is still open" came from #317. It now describes the shipped behaviour.

## Evidence

This is a backend/CLI change, so there is no UI or screenshot. `./quality.sh` passed on the final head (9a7d22e): fmt, clippy `-D warnings`, 860 lib tests, the integration and example tests, and rustdoc `-D warnings`.

Bounded multi-epoch comparison, printed by `repeated_short_epochs_advance_both_visit_kinds_and_beat_no_history` with `--nocapture`:

- Setup: 6 epochs, 8 visits per epoch, 29 hidden neurons. 20 of their edges rank and 8 do not, and 3 old-corpus wins are present.

| | Unique visits | Neurons | Ranked edges | Unranked edges | New visits per epoch |
|---|---|---|---|---|---|
| With lifetime history | 28 | 13 | 7 | 8 | 8, 4, 4, 4, 4, 4 |
| Without history | 24 | 12 | 5 | 7 | — |

```mermaid
flowchart LR
    C["corpus identity"] --> S["exploration_seed<br/>(--seed overrides)"]
    S --> K["explore_key(seed, visit key)"]
    K --> P["priority stream<br/>old-corpus wins, strategy order,<br/>ranked edges head the synapse half"]
    K --> G["age stream<br/>never visited, then longest unvisited<br/>across epochs; ties by key"]
    P --> A["block A: current-epoch unchecked,<br/>alternating, priority first"]
    G --> A
    A --> B["block B: screened this epoch,<br/>stalest first"]
    R["replay pass"] --> W["one sweep batch"] --> R
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — use the existing canonical corpus identity and stable candidate identity (hidden UUID / existing synapse visit key) for deterministic pseudo-random exploration ordering — evidence: `ockham/src/ordering.rs::a_corpus_identity_fixes_the_seed_and_a_new_corpus_scrambles_the_order`, `ockham/src/run.rs::independent_runs_over_one_corpus_walk_the_same_order` — reviewer: met
- **met** — For unchanged priority, the relative order of surviving candidates must not depend on input enumeration, process, host, restart or unrelated topology edits — evidence: `ockham/src/sweep.rs::enumeration_order_does_not_change_the_sweep_or_its_identity`, `ockham/src/ordering.rs::removing_an_unrelated_visit_leaves_the_survivors_in_order` — reviewer: partial — reason: the reviewer noted that the count-based mixes can shift one list against another after a topology edit; those mixes are the priority layer the issue's "For unchanged priority" excludes, and every explore-key-ordered list keeps its survivors' order (see Essential Design Decisions)
- **met** — Preserve explicit seed override for reproducible experiments — evidence: `ockham/src/run.rs::an_explicit_seed_replays_a_recorded_order` — reviewer: met
- **met** — Reuse the existing shared screening history to prioritise never-visited and longest-unvisited candidates across corpus epochs, while retaining current-epoch unchecked-first progress — evidence: `ockham/src/sweep.rs::old_epoch_history_orders_the_age_slots_but_never_suppresses_a_visit` — reviewer: met
- **met** — Do not let old-corpus winner replay or the #308 ranked prefix monopolise the budget — evidence: `ockham/src/run.rs::replay_yields_a_sweep_batch_between_ranked_edge_passes`, `ockham/src/run.rs::repeated_short_epochs_advance_both_visit_kinds_and_beat_no_history` — reviewer: partial — reason: the reviewer noted the ranked-prefix bound is in the unchecked-first layer only; that layer is on whenever a learnings cache exists, and without one there is no history across runs to starve, while the replay throttle always applies
- **met** — Choose a simple deterministic scheduling approach; avoid extra configuration unless necessary — evidence: `ockham/src/sweep.rs` `Sweep::prefer_unchecked` (reuses `ordering::blend`, no new flag) — reviewer: met
- **met** — Old coverage is scheduling evidence only, never a current-corpus verdict; retain the existing authoritative score/validation acceptance rules and current-epoch coverage accounting — evidence: `ockham/src/run.rs::old_epoch_coverage_neither_suppresses_nor_counts_as_current` — reviewer: met
- **met** — Preserve #308 ranked-edge scoring semantics; only candidate selection changes — evidence: `ockham/src/ordering.rs::ranked_edges_lead_the_order_smallest_product_first` (unchanged and passing) — reviewer: met
- **met** — Use the existing fleet learnings cache, no central cursor, new database, coordination service or rehash of the whole corpus — evidence: `ockham/src/run.rs` `lifetime_last_seen` from `learnings::latest_screen_by_uuid` — reviewer: met
- **met** — Unavailable history must degrade gracefully to corpus-seeded exploration — evidence: `ockham/src/run.rs::corrupt_screen_history_is_nonfatal_and_keeps_the_corpus_order` — reviewer: met
- **met** — same corpus across independent runs — evidence: `ockham/src/run.rs::independent_runs_over_one_corpus_walk_the_same_order` — reviewer: met
- **met** — changed corpus — evidence: `ockham/src/run.rs::a_changed_corpus_scrambles_the_order` — reviewer: met
- **met** — reordered input — evidence: `ockham/src/ordering.rs::exploration_orders_ignore_enumeration_order`, `ockham/src/sweep.rs::enumeration_order_does_not_change_the_sweep_or_its_identity` — reviewer: met
- **met** — surviving visit order after topology edits — evidence: `ockham/src/ordering.rs::removing_an_unrelated_visit_leaves_the_survivors_in_order` — reviewer: partial — reason: the same scope as the "For unchanged priority" entry above; the per-list exploration order is what the test pins, and the count-based mixes are priority
- **met** — both visit kinds make progress across repeated short corpus epochs even with a large persistent ranked prefix / historical wins — evidence: `ockham/src/run.rs::repeated_short_epochs_advance_both_visit_kinds_and_beat_no_history` — reviewer: met
- **met** — already visited current-epoch work is not repeated unnecessarily — evidence: `ockham/src/run.rs::a_rebuild_without_a_store_does_not_rewalk_what_the_run_reached`, `ockham/src/run.rs::a_confirmed_winner_from_batch_one_joins_batch_twos_bundles` — reviewer: partial — reason: the reviewer found a rebuild with unchecked-first off re-walking this run's visits; fixed after review in cbf79d6 and 9a7d22e (`Sweep::defer_visited`), and both tests fail without it
- **met** — stale historical evidence cannot suppress or accept a current-corpus cut — evidence: `ockham/src/run.rs::old_epoch_coverage_neither_suppresses_nor_counts_as_current` — reviewer: met
- **met** — missing/corrupt history is nonfatal — evidence: `ockham/src/run.rs::corrupt_screen_history_is_nonfatal_and_keeps_the_corpus_order` — reviewer: met
- **met** — Verify explicit seed replay — evidence: `ockham/src/run.rs::an_explicit_seed_replays_a_recorded_order` — reviewer: met
- **met** — Include a small bounded multi-epoch comparison demonstrating unique coverage, not a long live-data benchmark — evidence: `ockham/src/run.rs::repeated_short_epochs_advance_both_visit_kinds_and_beat_no_history` (table above) — reviewer: met
- **met** — Keep implementation small and native Rust; no scoring-policy changes — evidence: diff touches ordering, sweep and run selection only — reviewer: met
- **unrequested** — `replay_waits` also throttles replay of current-corpus wins, not only old-corpus ones — reviewer: unrequested — reason: ranked-edge wins replay one per pass whatever their corpus, so any long list could use up a chunk; this is scheduling only
- **unrequested** — the public `draw_seed` and its `lib.rs` re-export are removed — reviewer: unrequested — reason: the corpus-derived seed made it obsolete, and nothing in the crate calls it
- **unrequested** — existing test expectations updated for the alternation (listed under Test Plan) — reviewer: unrequested — reason: block A's order is the contract the issue changes; every assertion that still holds was kept

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — the claim that a rebuild advances coverage held only with unchecked-first on; with it off, a post-accept rebuild re-walked the same order — evidence: `ockham/src/run.rs:1600` — reason: fixed in this diff (`Sweep::defer_visited` in `fresh_sweep`, README sentence scoped, commits cbf79d6 and 9a7d22e)
- **clean** — the repo has no `CODING-STANDARDS.md`, so the reviewer used `CONTRIBUTING.md` principles 1–8 and found no rule marked review-enforced. It checked: acceptance and validation untouched, the creature never written, the clippy allow matching its neighbours, markdownlint, no named-but-absent tests, no workflow changes. Each changed test expectation still fails without its code. Optional notes it raised: the README "Its size" antecedent (fixed in this diff); `replay_waits` resets on a batch that filled nothing; `lifetime_last_seen` is not updated during a run (this run's own screens already sit in block B).

## Test Plan

New tests:

- `ockham/src/ordering.rs`: `exploration_orders_ignore_enumeration_order`, `removing_an_unrelated_visit_leaves_the_survivors_in_order`, `a_corpus_identity_fixes_the_seed_and_a_new_corpus_scrambles_the_order`.
- `ockham/src/sweep.rs`:
  - `old_epoch_history_orders_the_age_slots_but_never_suppresses_a_visit` (age slots run never-visited, oldest, recent; still a permutation)
  - `enumeration_order_does_not_change_the_sweep_or_its_identity`
  - `defer_visited_keeps_both_groups_in_order_and_is_a_permutation`, `defer_visited_with_an_empty_set_leaves_the_order_unchanged`, `defer_visited_leaves_already_visited_entries_untouched`
- `ockham/src/run.rs`:
  - `independent_runs_over_one_corpus_walk_the_same_order`, `a_changed_corpus_scrambles_the_order`, `an_explicit_seed_replays_a_recorded_order`
  - `old_epoch_coverage_neither_suppresses_nor_counts_as_current`, `corrupt_screen_history_is_nonfatal_and_keeps_the_corpus_order`
  - `replay_yields_a_sweep_batch_between_ranked_edge_passes`. Observed failing with the `replay_waits` gate disabled, with journal kinds `["full", "full", "full", "batch", …]`; it passes with the gate.
  - `repeated_short_epochs_advance_both_visit_kinds_and_beat_no_history`
  - `a_rebuild_without_a_store_does_not_rewalk_what_the_run_reached`. Observed failing with the `defer_visited` call removed.

Existing tests edited:

- `sweep.rs::unchecked_keep_strategy_order_and_screened_recycle_oldest_first`
  - Obsolete: "block A keeps strategy order". The issue asks for "bounded/interleaved capacity … for unbiased/age-based exploration".
  - Kept: the block-B oldest-first and A-before-B assertions.
  - Block A is now checked by `assert_alternates`: it is a permutation, slot 0 is the strategy's first visit, slots 0, 2, 4 … follow strategy order, and slots 1, 3, 5 … follow explore-key order.
- `sweep.rs::an_empty_screen_set_leaves_the_order_unchanged` is renamed `an_empty_screen_set_keeps_every_visit_and_alternates_the_two_streams`, because the old name became false. The permutation check is kept and the alternation is checked as above.
- `run.rs::the_run_screens_never_checked_neurons_before_stale_ones`
  - The fixture now uses `candidates = 10`, because a 2-visit batch is now one priority slot plus one age slot.
  - No assertion changed. The "no stale neuron is revisited before the unchecked ones" check still fails if unchecked-first breaks.
- `run.rs::an_extended_corpus_starts_a_new_epoch_and_keeps_the_old_records`
  - Old assertion: `old == new`.
  - New assertions: at least one visit the old epoch checked is screened again, so old records do not suppress; and at least one visit the old epoch never reached is screened, which is the age stream's job.
- `run.rs::a_finished_sweep_then_a_corpus_change_publishes_fresh_epoch_coverage`: the prior-epoch revisit split changed from 1 neuron + 1 synapse to 0 + 2, because the alternation moved which visits the first batch reaches. The total of 2 is unchanged.
- `run.rs::a_replay_accept_still_spends_the_rest_of_the_budget_on_coverage`: the tail's neuron visits changed from `["h_b", "h_c"]` to `["h_c", "h_e"]`. The 6-visit count and every other assertion are unchanged.
- `run.rs::carried_winner_run` fixture seed changed from 1 to 5.
  - The first post-review run, with `defer_visited` in place, failed at seed 1: `a_confirmed_winner_from_batch_one_joins_batch_twos_bundles` came out with one bundle, because batch two's pair cut the same neuron twice. Seeds 2–4 failed the same way.
  - Its `bundles.len() >= 2` assertion is unchanged. At seed 5 it fails with `defer_visited` removed (`["b000"] from 2 candidates`), so it guards the rebuild fix.

Results:

- `./quality.sh < /dev/null` exited 0 on 9a7d22e ("All quality checks passed!", lib `860 passed; 0 failed`).
- The new tests were written alongside the change. Only the two named above were observed failing against the unfixed behaviour.

## Not done / remaining risk

- Some parts of the walk mix lists, so their positions follow the counts: the neuron/synapse interleave, the ranked prefix, and the priority/age turns. A topology edit can shift one list's visits against another's there. Only the order within each list is pinned by tests.
- With `--unchecked-first=false` or no learnings cache, the ranked prefix still leads the synapse half of the walk; only the replay throttle and the restart deferral apply.
- There is no live-data run. The multi-epoch figures come from the bounded fixture simulation only.
- Removing `draw_seed` from the library API would break any external caller that imports it. No caller exists in this repository.
