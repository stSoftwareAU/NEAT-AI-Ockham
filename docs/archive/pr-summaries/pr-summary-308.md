# Rank single-synapse visits by source-range product (#308)

## Summary

The synapse half of the sweep now puts **ranked edges** ahead of the seeded
shuffle. A ranked edge is an untyped single synapse into a smooth squash whose
destination keeps a fan of at least 2, with `|weight|` outside the
`[1e-6, 3e-6]` band that already lost. Ranked edges are walked smallest
`|weight| × source range` first. Each one is batched, screened and full-scored
on its own. The sample rejects it only when it is clearly worse. It is accepted
on any strictly higher full-corpus score and never joins a bundle. Every other
pair keeps the shuffle. Closes #308.

## Spec

### Intent and Rationale

- Paired full-corpus runs keep winning with exactly these edges, about 1e-8 of score each (NEAT-AI-core#895). The old uniform shuffle reached them late, and a 1% screen at `--screen-threshold 0` cannot see a 1e-8 change, so sample noise decided them.
- Under the default `--min-improvement` (1e-6) every such win was refused at full scoring, so ordering alone would not have been enough. A ranked edge is accepted at `delta > 0`, as the issue says: "Accept only a strictly higher full-corpus score".
- Each ranked edge forms a batch of its own (`Sweep::fill_batch_ranked_alone`), so it is never bundled with other candidates and never loses a cohort to another candidate. Losing a cohort would file its verdict as a rejection for seven days.

### Essential Design Decisions

- There is one owner of the rule: `ordering::RankedEdges::product`, built once per walk in O(E + N). `ranked_edge_product` is its one-off wrapper. `synapse_order`, `Sweep::fill` and the bundle filter in `promote::evaluate_full` all read it. Source ranges come from `stats::SourceRanges::get` (max − min of a measured hidden neuron or input, `0` for a constant).
- "Smooth" means the squash parses, is not an aggregate, and is not one of Step, Bipolar, StdInverse, Exponential, LogSigmoid or Tan. That list repeats NEAT-AI-core's `SquashType::is_discontinuous`, which is `pub(crate)` at the pinned v0.31.8, so Ockham cannot call it. The copy is marked in `has_smooth_squash`.
- "Clearly worse" reuses the ladder's existing margin. On a stage whose reject margin is above zero, the sample rejects a ranked edge only at a sampled Δ ≤ −margin. A stage with no margin, such as the fixed-rate single-stage control, uses `DEFAULT_SCREEN_REJECT_MARGIN` (0.01). A laxer `--screen-threshold` still applies.
- In the coverage tail nothing is full-scored, so the tail ranks nothing: `Sweep::fill` computes `range_product` only for `fill_batch_ranked_alone`, so every tail visit is batched and screened as it was before this change and files its screen record. Group proposals are skipped for a batch that holds a ranked edge, so nothing joins its cohort.
- Replay rebuilds a known win with the product `RankedEdges::product` returns on the incumbent. A replayed ranked edge is scored alone as an individual at the strictly-higher floor, one per cohort (its own `evaluate_full`, with no combined plans or group plans beside it), and is kept out of the combined replay plans and the individual probe, which only take the unranked wins. A cohort files every non-winner `Rejected` at its own delta, so sharing a cohort would have filed a second 1e-8 edge under the floor and suppressed it; the edges left over replay in the following passes. So an edge accepted on a gain below `--min-improvement` is cut again instead of being filed `Rejected` (and suppressed by `known_failures` for seven days).

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@4a6c4a93328b — since 2026-12-05T23:37:26Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The issue's own figures and NEAT-AI-core#895 put the gain at about one synapse of complexity (~1e-8). In that series, Minimum, Maximum and Step targets were left alone, which is where the "smooth" definition comes from.

## Evidence

This is a backend/CLI change, so there is no UI or screenshot. `./quality.sh` passed on the final head: fmt, clippy `-D warnings`, the lib tests (826 passed), the integration and example tests, rustdoc `-D warnings`, and the deny and audit stages.

```mermaid
flowchart LR
    P["distinct synapse pairs"] --> R{"RankedEdges::product"}
    R -->|Some| K["ranked prefix<br/>smallest |w| × range first"]
    R -->|None| S["seeded shuffle"]
    K --> O["synapse half"]
    S --> O
    O --> I["interleave with hidden order"]
    I --> F{"ranked edge?"}
    F -->|yes| B1["batch of one → screen:<br/>reject only at Δ ≤ −margin"]
    B1 --> FS["full cohort alone, no bundles<br/>accept on Δ > 0"]
    F -->|no| BN["ordinary batch, screen, cohort,<br/>--min-improvement"]
```

## Test Plan

New tests:

- `ockham/src/stats.rs`
  - `source_range_is_max_minus_min_for_hidden_and_input_sources`
  - `source_range_of_a_constant_is_zero_without_any_measurement`
  - `source_range_of_an_output_unknown_or_unmeasured_source_is_none`
- `ockham/src/ordering.rs`
  - `ranked_edges_lead_the_order_smallest_product_first`
  - `equal_products_tie_by_visit_key`
  - `ranked_edge_product_is_weight_times_source_range`
  - Each exclusion is tested with an allowed control:
    - `a_typed_edge_stays_out_of_the_prefix_but_is_still_visited`
    - `an_aggregate_or_discontinuous_destination_ranks_nothing`
    - `a_destination_left_with_one_incoming_edge_is_not_ranked`
    - `the_lost_weight_band_is_excluded_inclusively`: 1e-6 and 3e-6 are out; 9e-7 and 3.1e-6 are in.
    - `an_unmeasured_source_is_not_ranked`
  - `synapse_order_on_a_large_creature_is_a_permutation_with_a_sorted_ranked_prefix` (2,000 hidden neurons, about 18,000 synapses; no timing assertion).
- `ockham/src/sweep.rs`
  - `a_candidate_carries_the_range_product_only_for_a_ranked_edge`
  - `a_ranked_edge_is_never_batched_with_another_candidate`
  - `a_ranked_edge_at_the_head_is_a_batch_of_one_while_the_plain_fill_batches_all`
  - `a_blocked_ranked_visit_files_its_skip_and_the_walk_continues`
  - `the_screen_rejects_a_ranked_edge_only_when_clearly_worse`
- `ockham/src/screening.rs`: `a_ranked_edge_on_the_single_stage_control_is_rejected_only_when_clearly_worse`
- `ockham/src/promote.rs`
  - `a_ranked_edge_is_accepted_on_a_one_synapse_gain_below_min_improvement`
  - `the_same_gain_on_an_unranked_candidate_is_not_accepted`
  - `a_ranked_edge_at_no_gain_or_a_loss_is_not_accepted`
  - `winners_that_are_all_ranked_edges_build_no_bundle_even_with_a_pool`
  - `a_ranked_edge_in_a_mixed_cohort_is_in_no_bundle`
- `ockham/src/sweep.rs` (added with the tail change): `the_plain_fill_tags_no_candidate_as_a_ranked_edge`. `a_candidate_carries_the_range_product_only_for_a_ranked_edge` and the `screen_at` helper now use `fill_batch_ranked_alone`, because the plain fill no longer tags anything. In `promote.rs` the `built` test helper does the same, one visit per sweep.
- `ockham/src/run.rs`
  - `a_ranked_edge_is_accepted_on_a_gain_below_min_improvement`. This test goes end to end through `establish_run` with the default `--min-improvement` of 1e-6 and a full gain of 1e-8, and checks that the edge is gone from `best.json`.
  - `a_replayed_ranked_edge_is_cut_again_not_filed_as_rejected`: seeds an `Accepted` ranked-edge record with `full_delta` 1e-8, runs the replay at the default `--min-improvement`, and asserts the edge is cut again and no `Rejected` record is filed. Checked to fail when the replay candidate carries `range_product: None`.
  - `replayed_ranked_edges_are_scored_alone_not_in_a_combined_plan`: two seeded ranked-edge accepts, each scoring +1e-8, give a cohort of 1 individual and 0 bundles (never 2), no `Rejected` record, and the unchosen edge still returned by `ranked_confirmed`. Fails when two ranked edges share a cohort or the replay plans are built over every applied win.
  - `the_coverage_tail_screens_ranked_edges_like_any_other_visit`: the original fixture, with weight 1.0 into `output-0` (so those edges rank), on the coverage-tail path of `a_replay_accept_still_spends_the_rest_of_the_budget_on_coverage`. It asserts the tail files a record for 6 distinct visits, including an edge into `output-0`. Checked to fail when the tail tags ranked edges.

Existing tests whose fixtures were edited (no assertion changed):

- About 17 `run.rs` tests assert multi-candidate batches. On their fixtures an edge into `output-0` is now ranked, and a ranked edge is a batch of one, so those tests would have broken.
- To keep them on the ordinary batching path, their edges into `output-0` were moved into the lost band (`RANKED_EDGE_LOST_BAND.0`). That was done in `hidden_creature_with`, in `fan_in_paths`, and through the test helper `without_ranked_edges` for the two `wide_creature` tests.
- What those tests asserted still holds. The ranked path is covered by the new tests above.
- The coverage-tail tests (`a_replay_accept_still_spends_the_rest_of_the_budget_on_coverage`, `the_coverage_tail_screens_the_unchecked_neuron_first`, `the_coverage_tail_leaves_its_sampled_winners_unchecked`) do not use the batch-of-one fill, so they would not have needed the edit once the tail stopped ranking. They stay on the shared fixture; the same tail path on a creature that does have ranked edges is pinned by `the_coverage_tail_screens_ranked_edges_like_any_other_visit`. Replay over a ranked edge is pinned by the two replay tests above.

Other test edits:

- The `ScreenConfig` constructions in `sweep.rs` tests gained `ranked_threshold` equal to their `threshold`, so their behaviour is unchanged.
- The `synapse_order` tests take the new `stats` argument.

Results:

- `./quality.sh < /dev/null` on the final head exited 0 ("All quality checks passed!"). The lib result line read `826 passed; 0 failed`.
- These tests were written alongside the implementation. None was observed failing against the base branch first.

## Not done / remaining risk

- The `confirmed` funnel and winners counters still count a candidate as confirmed only when Δ > `--min-improvement`. A ranked edge applied on a smaller gain is counted under applied, not confirmed. The README funnel row says so.
- There is no deterministic work-count test for the O(E + N) index. The large-creature test checks the output only.
- The smooth-squash list is a copy of core's crate-private set. There is no test that fails if core's set changes.
- No independent Spec or Standards review sub-agents were dispatched, because the issue states no acceptance-criteria list.
