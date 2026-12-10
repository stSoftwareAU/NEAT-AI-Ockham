# PR Summary — Issue #309

## Summary

The sweep now offers a second candidate for each eligible single-synapse pair:
a **bare deletion** that removes the synapse with no bias compensation. Every
bias stays as it was and no neuron is removed. Core builds it, through
`prune_synapse` with no statistic, so core's own cleanup fixed point and
Ockham's validation guard still run. The bare deletion has its own visit key, `synapse␟from␟to␟bare`, so it gets its own
screen record, cached verdict and full-corpus score. A cached verdict for the
compensated `prune_edge` cut of the same pair no longer retires the pair
before the bare deletion has been scored. The compensated candidate is
unchanged and is still offered as its own visit. A bare deletion joins no
bundle and no combined replay plan, so it is accepted only on its own paired
full-corpus score and no other cut can carry it. Closes #309.

## Spec

### Intent and Rationale

- Folding a source's mean into the target bias is not bit-exact. When a cut
  saves only about 1e-8 of complexity, the fold's residual can make the sampled
  score fall, so the compensated cut loses even when deleting the synapse alone
  would win. The deletions accepted on NEAT-AI-core#895 were bare deletions.
- A separate visit key is how "a cached verdict for the compensated prune must
  not count" is met. It needs no change to the cache, coverage or
  screen-record format, because every one of them is already keyed by visit.

### Essential Design Decisions

- `ordering::EdgeShape::bare_deletable` is the one owner of eligibility. The
  pair must carry exactly one untyped synapse. The destination must have a
  smooth squash (the #308 `has_smooth_squash` rule, which excludes aggregates
  such as MINIMUM, MAXIMUM and IF, and STEP, BIPOLAR and the other
  discontinuous squashes). The destination needs at least three inward
  synapses, so the last inward synapse is never deleted. The source depends on
  its kind. An **input** neuron is always eligible, whatever its fan-out: it is
  never removed and validation asks nothing of its outgoing edges, so an
  input's only outgoing edge into a smooth fan-3 target is covered. A
  **hidden** source needs at least two outgoing synapses, because deleting its
  only outgoing edge fails validation and "do not remove the neuron" rules out
  the cleanup that would fix it. A **constant** source is not eligible, because
  core folds a fixed source's value even with no statistics, so the compensated
  cut is already the exact one.
- `RankedEdges::product` keeps exactly the #308 rule and now reads the
  structural part from `EdgeShape`. A bare key shares its pair's product, so a
  ranked bare deletion uses the existing ranked path: the lenient ranked
  screen, a cohort of its own, and acceptance on any strictly higher paired
  full-corpus score. An unranked bare deletion keeps the ordinary threshold and
  the `--min-improvement` floor. Each sibling is judged only against the
  creature it was cut from.
- Coverage counts **edge visits**. `coverage::synapse_visits` returns
  `sweep::edge_visits`, so the `synapses` figure (kept under that key in
  `coverage.json`, with `synapsesChecked`) is one per ordered pair plus one per
  bare-eligible pair, and an eligible pair counts twice. Every published label
  now says `edge visits` instead of edges: the `Coverage::synapses` doc, the
  `sweep` subject clause (`N/M edge visits`), the `synapses:` line of
  `coverage.txt` (`N of M edge visits checked this epoch`), the `snapshot:`
  arithmetic (`H hidden + E edge visits = V visits`) and the `lifetime:` and
  `never:` lines, and the `eta:` clause (`N neurons + M edge visits eligible`,
  from `Throughput::lines`). The README coverage section, its mermaid node and
  contract example, and the `docs/grq-integration.md` snapshot and `eta:` text
  say the same. No JSON key changed, so
  an older `coverage.json` still reads.
- `prune::prune_edge_uncompensated` builds the bare candidate through core:
  it calls `prune_edge(.., None, None)`, so neat-core takes its `NoStatistics`
  branch (no bias fold, no correlated share) and still runs `cleanup_creature_with`.
  Ockham keeps no rewrite of its own, and `docs/pruning-ownership.md` records
  the capability as core's, with no exception. The candidate reports the target
  under `uncompensated` with core's reason `no-statistics`, and `dropped_mean`
  is `None`. If core did fold (a fixed source) the helper refuses the result
  rather than passing it off as a bare deletion; eligibility keeps constants
  out in the first place. The constant-source remainder is recorded as
  `blocked: stSoftwareAU/NEAT-AI-core#917` (the owner's core request for an
  uncompensated, bias-unchanged deletion), not an Ockham rewrite.
- `parse_synapse_key` returns the endpoints for both key forms, so cascade
  estimates, replay, bundles, throughput and `assumed_kind` treat a bare key as
  the same edge. An older binary parses a bare key as no edge and filters it
  out of its cache reads. If the compensated cut cannot be compensated (an
  unmeasured, non-constant source), the two siblings build the same creature
  and both are scored. This is accepted as a rare cost.
- A bare deletion, ranked or not, is never a bundle member. In
  `promote::evaluate_full` the `not_ranked` filter also drops every
  `is_bare_deletion_key`, for fresh winners and for the carried pool, so it is
  scored only as an individual (`i…` stem). It is accepted on its own delta:
  strictly higher when ranked, above `--min-improvement` when unranked. That
  also means the compensated and bare siblings of one pair can never share a
  plan, where the second would read as already gone, so `bundle_plans` is
  unchanged. Replay does the same: `run::split_replay_wins` keeps an unranked
  bare key out of the plain wins that `replay_plans` combines, and scores it as
  an individual beside the plans. The failed-plan probe still covers the plain
  wins only. `visit_present` and `apply_bundle` are unchanged.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@7409b71642c6 — since
  2026-12-05T23:37:31Z (issue opened) — 0 overlapping, 0 cited by an owner,
  0 delivered by this issue. Classification: **actionable**.
- neat-core v0.31.11 has no dedicated uncompensated synapse request, but
  `prune_synapse` with no statistic is one for every non-fixed source: it
  leaves the bias alone and names the target `no-statistics`. For a fixed
  source (a constant) it folds the value anyway. I confirmed both by reading
  `prune_synapse.rs` in the pinned checkout.

## Evidence

This is a backend and CLI change, so there is no UI evidence.

```mermaid
flowchart LR
    P["eligible pair (EdgeShape::bare_deletable)"] --> K1["synapse␟from␟to"]
    P --> K2["synapse␟from␟to␟bare"]
    K1 --> C["prune_edge: core folds the mean into the bias"]
    K2 --> D["prune_edge_uncompensated: core, no statistic, bias untouched"]
    C --> S1["own screen record, verdict and full score"]
    D --> S2["own screen record, verdict and full score"]
```

## Test Plan

- On the working tree (on top of 7f3e93e) these passed: `cargo fmt --all --check`,
  `cargo clippy --workspace --all-targets --all-features -- -D warnings`,
  `cargo test --workspace --all-features` (881 lib tests plus the integration
  and doc tests) and `markdownlint-cli2`. The deny and audit checks of
  `quality.sh` and its shell checks were not re-run here; CI runs them on the
  pushed head.
- New tests:
  - `ockham/src/prune.rs`:
    - `uncompensated_cut_removes_only_the_one_edge_and_touches_no_bias`
    - `uncompensated_cut_differs_from_the_compensated_prune_which_moves_the_bias`
    - `uncompensated_cut_keeps_an_input_whose_only_edge_it_removes`
    - `uncompensated_cut_refuses_a_constant_source_core_folds_anyway`
    - `uncompensated_cut_refuses_an_absent_pair`
  - `ockham/src/sweep.rs`:
    - `a_bare_deletion_key_round_trips_and_is_told_apart`
    - `proposing_the_bare_key_keeps_the_bias_while_the_compensated_key_moves_it`
    - `a_bare_key_on_an_ineligible_pair_is_blocked` (STEP, BIPOLAR, MINIMUM,
      MAXIMUM, a typed IF-role edge, fan-in 2, and a hidden source with one
      outgoing edge)
    - `an_inputs_only_outgoing_edge_gets_a_bare_visit_and_a_constants_does_not`:
      an input whose only outgoing edge feeds a fan-3 smooth target has a bare
      visit in `edge_visits`, `present_visits` and `visit_present`, proposing it
      builds a creature with every bias unchanged and the input kept, and a
      constant source gets only the compensated visit.
    - `an_eligible_pair_yields_both_visits_and_each_ineligible_shape_only_the_compensated_one`
    - `a_verdict_avoided_for_the_compensated_key_does_not_hide_the_bare_key`
    - `a_ranked_bare_candidate_carries_its_pairs_range_product_and_is_batched_alone`
  - `ockham/src/promote.rs`:
    - `an_unranked_bare_deletion_is_in_no_bundle_and_is_judged_on_its_own_delta`:
      an unranked bare winner (a weight in the lost band) beside two neuron
      winners and a carried compensated sibling. The neurons and the sibling
      still bundle, but no scored bundle holds the bare key, and the bare key is the accepted winner on its own
      delta.
  - `ockham/src/run.rs`:
    - `replay_keeps_a_bare_deletion_out_of_the_combined_plain_wins`: an
      unranked bare key is its own replay bucket, a ranked bare key stays
      ranked, and no `replay_plans` plan holds a bare key.
  - `ockham/src/throughput.rs`:
    - `a_sub_six_minute_eta_and_a_single_neuron_render_honestly` now also pins
      `3 neurons + 6 edge visits eligible` and `1 edge visit eligible`.
  - `ockham/src/coverage.rs`:
    - `a_bare_eligible_pair_counts_two_edge_visits_and_the_lines_say_so`: three
      inputs into one smooth fan-3 output are 3 edges and 6 edge visits. It
      pins the summary clause, the `synapses:` line and the snapshot
      arithmetic (`0 hidden + 6 edge visits = 6 visits`).
  - `ockham/src/ordering.rs`:
    - `the_bare_key_follows_the_compensated_key_in_the_ranked_prefix`
- Edited existing tests. Each change follows from the new visits; no
  assertion was removed:
  - `coverage::tests` and `run::tests` that pin published text (the
    `synapses:`, `snapshot:`, `lifetime:` and `never:` lines and the subject
    clause): the base behaviour that no longer holds is the noun `edges` (or
    `synapses`) for a figure that now counts bare visits as well. What remains
    is every figure and the line layout, unchanged. The new wording is covered
    by `ockham/src/coverage.rs::a_bare_eligible_pair_counts_two_edge_visits_and_the_lines_say_so`
    and the edited tests themselves.
  - `ordering::tests::synapse_order_covers_every_distinct_pair_exactly_once`,
    the `prefix` helper and
    `synapse_order_on_a_large_creature_is_a_permutation_with_a_sorted_ranked_prefix`:
    the expected set or length is now `sweep::edge_visits`, because the order
    now holds bare visits. The permutation and no-repeat assertions are kept.
  - `sweep::tests::expected_synapse_keys` and `run::tests::seed_synapse_screens`
    (helpers): these now build from `edge_visits`, so "every visit exactly
    once" and "edge half already checked" still cover the whole pool.
  - `run::tests::a_replay_accept_still_spends_the_rest_of_the_budget_on_coverage`:
    the expected tag is now `sweep 6/14` instead of `sweep 6/13`. The bypass
    edge left by the cut is eligible for a bare deletion, which adds one visit
    to the denominator. The tag-at-finish assertion is unchanged.
  - `run::tests::the_coverage_tail_screens_the_unchecked_neuron_first`: the
    batch size is now 3 instead of 2. The bypass edge now brings two
    never-screened visits. The assertion that the unchecked neuron is screened
    before any stale one is unchanged.
  - `run::tests::a_search_accept_reports_one_snapshot_in_the_subject_and_the_description`:
    the expected final snapshot is now 7 of 10 visits (70.0%) instead of 5 of 5
    (100.0%). Each of the five inputs has one outgoing edge, which is now
    eligible for a bare deletion, so the snapshot has five more visits. The base
    behaviour that no longer holds is that those edges have a single visit. What
    remains is that the subject and the description render one final snapshot,
    asserted in the same test along with the JSON's agreement with the text.
- Not observed: the executor did not report the new tests failing on the
  unfixed code. Most of them call functions that did not exist before this
  change (`prune_edge_uncompensated`, `bare_deletion_key`, `edge_visits`), so
  they could not compile on the base.

## Not done

- There is no end-to-end run test in which the compensated sibling loses and
  the bare sibling is accepted. Acceptance reuses the existing #308 ranked path
  and its tests, and the new test only shows that a bare candidate enters that
  path (`range_product` set, batched alone).
- There was no live-data run, and I did not measure how much the larger visit
  pool costs on a production creature.
- No Spec or Standards reviewer was dispatched, because the issue has no
  acceptance-criteria list.
