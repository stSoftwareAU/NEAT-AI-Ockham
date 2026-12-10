# PR Summary — Issue #309

## Summary

The sweep now offers a second candidate for each eligible single-synapse pair:
a **bare deletion** that removes the synapse and changes nothing else. Every
bias stays as it was, no neuron is removed and no cleanup runs. The bare
deletion has its own visit key, `synapse␟from␟to␟bare`, so it gets its own
screen record, cached verdict and full-corpus score. A cached verdict for the
compensated `prune_edge` cut of the same pair no longer retires the pair
before the bare deletion has been scored. The compensated candidate is
unchanged and is still offered as its own visit. A bundle plan holds at most
one of the two siblings, so a plan never fails because its first sibling
already removed the edge. Closes #309.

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
  synapses, so the last inward synapse is never deleted. The source needs at
  least two outgoing synapses. That last condition is an assumption: deleting
  a hidden source's only outgoing edge fails validation, and "do not remove the
  neuron" rules out the cleanup that would fix it. Inputs and constants are
  held to the same rule.
- `RankedEdges::product` keeps exactly the #308 rule and now reads the
  structural part from `EdgeShape`. A bare key shares its pair's product, so a
  ranked bare deletion uses the existing ranked path: the lenient ranked
  screen, a cohort of its own, and acceptance on any strictly higher paired
  full-corpus score. An unranked bare deletion keeps the ordinary threshold and
  the `--min-improvement` floor. Each sibling is judged only against the
  creature it was cut from.
- `prune::delete_synapse` is the one edit Ockham makes itself instead of
  asking core, and `docs/pruning-ownership.md` records the exception. Core's
  `prune_synapse` folds a constant source's value even when given no
  statistics, so passing `None` does not give a bare deletion. The result still
  passes through `validate_creature`. It reports the target under
  `uncompensated` with reason `bare-deletion`.
- `parse_synapse_key` returns the endpoints for both key forms, so cascade
  estimates, replay, bundles, throughput and `assumed_kind` treat a bare key as
  the same edge. An older binary parses a bare key as no edge and filters it
  out of its cache reads. If the compensated cut cannot be compensated (an
  unmeasured, non-constant source), the two siblings build the same creature
  and both are scored. This is accepted as a rare cost.
- `promote::bundle_plans` lets at most one visit per (from, to) pair into a
  bundle. Both siblings can win in the same batch, or one can win fresh while
  the other is carried in the pool. Whichever sibling a plan applies first
  removes the edge, so `apply_bundle` would read the second as already gone
  and the whole plan would fail to build. The higher-ranked sibling (larger
  delta, ties broken by key) is kept, and fresh and carried members are
  treated the same, because every bundle plan is built here. `visit_present`
  and `apply_bundle` are unchanged. Replay is not affected: `apply_available`
  already skips a key whose edge has gone.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@7409b71642c6 — since
  2026-12-05T23:37:31Z (issue opened) — 0 overlapping, 0 cited by an owner,
  0 delivered by this issue. Classification: **actionable**.
- neat-core v0.31.11 has no uncompensated synapse request. I confirmed this
  by reading `prune_synapse.rs` in the pinned checkout.

## Evidence

This is a backend and CLI change, so there is no UI evidence.

```mermaid
flowchart LR
    P["eligible pair (EdgeShape::bare_deletable)"] --> K1["synapse␟from␟to"]
    P --> K2["synapse␟from␟to␟bare"]
    K1 --> C["prune_edge: core folds the mean into the bias"]
    K2 --> D["delete_synapse: edge alone, bias untouched"]
    C --> S1["own screen record, verdict and full score"]
    D --> S2["own screen record, verdict and full score"]
```

## Test Plan

- `./quality.sh < /dev/null` was run on the working tree with the
  `bundle_plans` sibling fix (on top of 6bf3111) and passed (exit 0): fmt,
  clippy `-D warnings`, 877 lib tests plus the integration and doc tests,
  rustdoc, and the deny and audit checks.
- New tests:
  - `ockham/src/prune.rs`:
    - `delete_synapse_removes_only_the_one_edge_and_touches_nothing_else`
    - `delete_synapse_differs_from_the_compensated_prune_which_moves_the_bias`
    - `delete_synapse_without_a_source_value_reports_no_dropped_mean`
    - `delete_synapse_refuses_an_absent_pair`
  - `ockham/src/sweep.rs`:
    - `a_bare_deletion_key_round_trips_and_is_told_apart`
    - `proposing_the_bare_key_keeps_the_bias_while_the_compensated_key_moves_it`
    - `a_bare_key_on_an_ineligible_pair_is_blocked` (STEP, BIPOLAR, MINIMUM,
      MAXIMUM, a typed IF-role edge, fan-in 2, and a source with one outgoing
      edge)
    - `an_eligible_pair_yields_both_visits_and_each_ineligible_shape_only_the_compensated_one`
    - `a_verdict_avoided_for_the_compensated_key_does_not_hide_the_bare_key`
    - `a_ranked_bare_candidate_carries_its_pairs_range_product_and_is_batched_alone`
    - `bundle_plans_hold_at_most_one_sibling_per_pair_and_every_plan_builds`:
      bundle plans built from both siblings of one pair plus another edge
      winner, once with each sibling ranked first. It asserts that every plan
      keeps only the stronger sibling and that every plan builds through
      `apply_bundle`. Before the `bundle_plans` fix it failed on head 6bf3111:
      the all-winners plan held both siblings and failed to build with
      "bundle: `synapse␟src␟d` already gone after a prior step".
  - `ockham/src/ordering.rs`:
    - `the_bare_key_follows_the_compensated_key_in_the_ranked_prefix`
- Edited existing tests. Each change follows from the new visits; no
  assertion was removed:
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
- Not observed: the executor did not report the new tests failing on the
  unfixed code. Most of them call functions that did not exist before this
  change (`delete_synapse`, `bare_deletion_key`, `edge_visits`), so they could
  not compile on the base.

## Not done

- There is no end-to-end run test in which the compensated sibling loses and
  the bare sibling is accepted. Acceptance reuses the existing #308 ranked path
  and its tests, and the new test only shows that a bare candidate enters that
  path (`range_product` set, batched alone).
- There was no live-data run, and I did not measure how much the larger visit
  pool costs on a production creature.
- No Spec or Standards reviewer was dispatched, because the issue has no
  acceptance-criteria list.
