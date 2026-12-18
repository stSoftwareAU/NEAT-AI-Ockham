//! Differential tests for `Sweep::prefer` (Issue #334).
//!
//! `prefer` must behave exactly like the per-preference scan it replaced, kept
//! as `prefer_reference`. Both of its paths are covered: the in-place one for
//! lists of up to `LINEAR_PREFER_MAX` (16) preferences, and the one-pass one
//! above that. Each case runs both on clones of the same sweep and asserts the
//! moved count and the whole `Sweep` agree. Then both walk on from the same
//! point (unchecked-first reorder and batch fills), and the candidates and skips
//! they visit must agree too.

#[path = "support/prefer_reference.rs"]
mod prefer_reference;

use std::collections::{HashMap, HashSet};

use neat_ai_ockham::fixtures::wide_creature;
use neat_ai_ockham::learnings::{
    HistoricalLearning, LEARNINGS_FORMAT_VERSION, Learning, Outcome, SCREENS_FORMAT_VERSION,
    ScreenOutcomeKind, Screened, prior_corpus_priority,
};
use neat_ai_ockham::ordering::{Ordering, OrderingConfig};
use neat_ai_ockham::stats::{ActivationStats, NeuronStats};
use neat_ai_ockham::sweep::{Sweep, parse_synapse_key, synapse_key};
use neat_core::CreatureExport;

use prefer_reference::prefer_reference;

/// Splitmix64: a tiny seeded generator for choosing test cases.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in `0..n`. `n` must be non-zero.
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

fn names(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_string()).collect()
}

/// A sweep whose order and cursor the test sets directly.
fn sweep_with_order(order: &[&str], next: usize) -> Sweep {
    let mut sweep = Sweep::new(&wide_creature(1, 1, "TANH"), 1);
    sweep.order = names(order);
    sweep.next = next;
    sweep
}

/// Non-zero stats for every hidden neuron, so the walk has candidates to give.
fn stats_for(creature: &CreatureExport) -> ActivationStats {
    let mut stats = ActivationStats::empty();
    stats.neurons = creature
        .neurons
        .iter()
        .enumerate()
        .filter(|(_, n)| n.neuron_type == "hidden")
        .map(|(i, n)| NeuronStats {
            uuid: n.uuid.clone(),
            neuron_index: i,
            count: 1_000,
            mean: 0.25,
            variance: 0.1,
            std_dev: 0.316,
            mean_abs: 0.25,
            min: -1.0,
            max: 1.0,
        })
        .collect();
    stats
}

/// A preference list of `len` entries drawn from `order`, with misses and
/// repeats mixed in.
fn draw_prefs(rng: &mut Rng, order: &[String], len: usize) -> Vec<String> {
    let mut prefs: Vec<String> = Vec::with_capacity(len);
    for i in 0..len {
        let pick = match rng.below(10) {
            0 => format!("ghost-{i}"),
            1 if !prefs.is_empty() => prefs[rng.below(prefs.len())].clone(),
            _ if !order.is_empty() => order[rng.below(order.len())].clone(),
            _ => format!("ghost-{i}"),
        };
        prefs.push(pick);
    }
    prefs
}

/// Apply one `prefer` to each implementation and assert they agree.
fn prefer_step(fast: &mut Sweep, slow: &mut Sweep, uuids: &[String], label: &str) -> usize {
    let moved = fast.prefer(uuids);
    assert_eq!(moved, prefer_reference(slow, uuids), "{label}: moved count");
    assert_eq!(fast, slow, "{label}: whole sweep");
    moved
}

/// Walk both sweeps on from the same point and assert they visit the same things.
fn assert_same_walk(fast: &mut Sweep, slow: &mut Sweep, c: &CreatureExport, label: &str) {
    let stats = stats_for(c);
    let screened: HashSet<String> = fast.order.iter().step_by(3).cloned().collect();
    let oldest_first: Vec<String> = fast.order.iter().rev().cloned().collect();
    let last_seen: HashMap<String, u64> = fast
        .order
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == 0)
        .map(|(i, visit)| (visit.clone(), i as u64))
        .collect();
    fast.prefer_unchecked(&screened, &oldest_first, &last_seen);
    slow.prefer_unchecked(&screened, &oldest_first, &last_seen);
    assert_eq!(fast, slow, "{label}: after prefer_unchecked");
    for round in 0..3 {
        let (cand_f, skip_f) = fast.fill_batch(c, &stats, 5);
        let (cand_s, skip_s) = slow.fill_batch(c, &stats, 5);
        let uuids_f: Vec<&str> = cand_f.iter().map(|x| x.uuid.as_str()).collect();
        let uuids_s: Vec<&str> = cand_s.iter().map(|x| x.uuid.as_str()).collect();
        assert_eq!(uuids_f, uuids_s, "{label}: candidate uuids, round {round}");
        let reasons_f: Vec<(&str, &str)> = skip_f
            .iter()
            .map(|x| (x.uuid.as_str(), x.reason.as_str()))
            .collect();
        let reasons_s: Vec<(&str, &str)> = skip_s
            .iter()
            .map(|x| (x.uuid.as_str(), x.reason.as_str()))
            .collect();
        assert_eq!(reasons_f, reasons_s, "{label}: skip reasons, round {round}");
        // Debug prints every f64 at full precision, so this also compares the floats.
        assert_eq!(
            format!("{cand_f:?}{skip_f:?}"),
            format!("{cand_s:?}{skip_s:?}"),
            "{label}: candidate and skip detail, round {round}"
        );
        assert_eq!(fast, slow, "{label}: after fill_batch, round {round}");
    }
}

fn accepted(uuid: &str, secs: u64) -> Learning {
    Learning {
        version: LEARNINGS_FORMAT_VERSION,
        scan_block_records: None,
        uuid: uuid.into(),
        kind: "ablation".into(),
        outcome: Outcome::Accepted,
        unix_secs: secs,
        host: "t".into(),
        full_delta: None,
        group: None,
    }
}

/// Rejected, but its own individual delta beat the bar: a confirmed win.
fn confirmed(uuid: &str, delta: f64, secs: u64) -> Learning {
    Learning {
        full_delta: Some(delta),
        ..accepted(uuid, secs)
    }
}

fn history(identity: &str, records: Vec<Learning>) -> Vec<HistoricalLearning> {
    records
        .into_iter()
        .map(|learning| HistoricalLearning {
            corpus_identity: identity.into(),
            learning,
        })
        .collect()
}

fn screen_in(uuid: &str, corpus: &str) -> Screened {
    Screened {
        blocked_reason: None,
        version: SCREENS_FORMAT_VERSION,
        scan_block_records: None,
        uuid: uuid.into(),
        kind: "ablation".into(),
        outcome: ScreenOutcomeKind::Loser,
        unix_secs: 1,
        host: "t".into(),
        corpus_identity: Some(corpus.into()),
    }
}

#[test]
fn hand_worked_orders_match_the_documented_result() {
    // Visited prefix [a]; tail [b, c, d, e]. d and b move, x is missing, the
    // second d has no occurrence left.
    let mut fast = sweep_with_order(&["a", "b", "c", "d", "e"], 1);
    let mut slow = fast.clone();
    let moved = prefer_step(&mut fast, &mut slow, &names(&["d", "x", "b", "d"]), "abcde");
    assert_eq!(moved, 2);
    assert_eq!(fast.order, names(&["a", "d", "b", "c", "e"]));

    // Repeated preference with two occurrences: the first two in the tail move.
    let mut fast = sweep_with_order(&["a", "x", "b", "x", "c"], 0);
    let mut slow = fast.clone();
    let moved = prefer_step(&mut fast, &mut slow, &names(&["x", "x", "c"]), "axbxc");
    assert_eq!(moved, 3);
    assert_eq!(fast.order, names(&["x", "x", "c", "a", "b"]));

    // A visit in the visited prefix does not count: the tail's first h0 and h1
    // move, then the next h0 does; the last h0 has nothing left.
    let mut fast = sweep_with_order(&["h0", "h1", "h0", "h1", "h0", "s1", "h2", "h3"], 2);
    let mut slow = fast.clone();
    let moved = prefer_step(
        &mut fast,
        &mut slow,
        &names(&["h0", "h1", "h0", "h0"]),
        "duplicates",
    );
    assert_eq!(moved, 3);
    assert_eq!(
        fast.order,
        names(&["h0", "h1", "h0", "h1", "h0", "s1", "h2", "h3"])
    );
}

#[test]
fn duplicate_visits_take_first_occurrence_first() {
    let order = ["h0", "h1", "h0", "s1", "h2", "h1", "h0", "h3"];
    for next in 0..order.len() {
        for prefs in [
            names(&["h0", "h1", "h0", "h0"]),
            names(&["h1", "h1", "h1"]),
            names(&["h3", "h0", "h2", "h0", "h1", "h9"]),
        ] {
            let mut fast = sweep_with_order(&order, next);
            let mut slow = fast.clone();
            prefer_step(
                &mut fast,
                &mut slow,
                &prefs,
                &format!("next={next} {prefs:?}"),
            );
        }
    }
}

#[test]
fn missing_visited_and_repeated_keys_are_ignored() {
    let c = wide_creature(2, 12, "TANH");
    let base = Sweep::new(&c, 7);
    let order = base.order.clone();
    let synapse_visit = synapse_key("input-0", "h2");
    let prefs = vec![
        order[0].clone(),
        order[1].clone(),
        order[10].clone(),
        order[10].clone(),
        "ghost".to_string(),
        synapse_visit,
        order[order.len() - 1].clone(),
        order[3].clone(),
    ];
    for next in [0, 4, order.len() - 1, order.len()] {
        let mut fast = base.clone();
        fast.next = next;
        let mut slow = fast.clone();
        prefer_step(&mut fast, &mut slow, &prefs, &format!("next={next}"));
        assert_same_walk(&mut fast, &mut slow, &c, &format!("missing next={next}"));
    }
}

#[test]
fn empty_and_exhausted_sweeps_do_nothing() {
    let c = wide_creature(2, 6, "TANH");
    let base = Sweep::new(&c, 3);
    let some = names(&[base.order[2].as_str(), "ghost"]);

    let mut fast = base.clone();
    let mut slow = base.clone();
    assert_eq!(prefer_step(&mut fast, &mut slow, &[], "empty list"), 0);

    let mut fast = base.clone();
    fast.next = fast.order.len();
    let mut slow = fast.clone();
    assert_eq!(prefer_step(&mut fast, &mut slow, &some, "exhausted"), 0);
    assert_eq!(fast.order, base.order);

    let mut fast = sweep_with_order(&[], 0);
    let mut slow = fast.clone();
    assert_eq!(prefer_step(&mut fast, &mut slow, &some, "empty sweep"), 0);
}

#[test]
fn repeated_calls_on_one_sweep_agree() {
    let c = wide_creature(3, 30, "TANH");
    let base = Sweep::new(&c, 21);
    let order = base.order.clone();
    let lists = [
        vec![order[9].clone(), order[2].clone()],
        vec![order[20].clone(), order[9].clone(), order[1].clone()],
        vec![order[2].clone(), "ghost".to_string()],
        (0..12)
            .map(|i| order[i * 3 % order.len()].clone())
            .collect(),
    ];
    let mut fast = base.clone();
    let mut slow = base.clone();
    for (round, prefs) in lists.iter().enumerate() {
        prefer_step(&mut fast, &mut slow, prefs, &format!("round {round}"));
        assert_same_walk(&mut fast, &mut slow, &c, &format!("round {round}"));
    }
}

#[test]
fn hits_at_the_end_of_the_tail_agree() {
    let c = wide_creature(2, 40, "TANH");
    let base = Sweep::new(&c, 5);
    let n = base.order.len();
    let prefs: Vec<String> = [n - 1, n - 2, n - 3, n - 1, n - 5]
        .iter()
        .map(|&i| base.order[i].clone())
        .chain(["ghost".to_string()])
        .chain([base.order[2].clone()])
        .collect();
    let mut fast = base.clone();
    fast.next = 2;
    let mut slow = fast.clone();
    prefer_step(&mut fast, &mut slow, &prefs, "tail end");
    assert_same_walk(&mut fast, &mut slow, &c, "tail end");
}

#[test]
fn list_sizes_around_the_linear_hashed_boundary_agree() {
    let c = wide_creature(2, 50, "TANH");
    let base = Sweep::new(&c, 33);
    let mut rng = Rng(0xB0A5);
    // 16 is the last in-place size, 17 the first hashed one; 40+ exercises the hash.
    for len in [0, 1, 2, 7, 8, 9, 10, 15, 16, 17, 18, 40, 41, 64, 120] {
        for next in [0, 3] {
            let prefs = draw_prefs(&mut rng, &base.order, len);
            let mut fast = base.clone();
            fast.next = next;
            let mut slow = fast.clone();
            prefer_step(
                &mut fast,
                &mut slow,
                &prefs,
                &format!("len={len} next={next}"),
            );
            assert_same_walk(&mut fast, &mut slow, &c, &format!("len={len} next={next}"));
        }
    }
}

#[test]
fn in_place_boundary_sizes_agree() {
    // Sizes 15 and 16 take the in-place path, 17 and 18 the one-pass path.
    // Each list mixes misses, repeats of earlier entries, and hits near the tail end.
    let c = wide_creature(2, 40, "TANH");
    let base = Sweep::new(&c, 19);
    let n = base.order.len();
    for len in [15, 16, 17, 18] {
        for next in [0, 2, n - 6] {
            let mut prefs: Vec<String> = Vec::with_capacity(len);
            for i in 0..len {
                let pick = match i % 4 {
                    0 => format!("missing-{i}"),
                    1 => base.order[n - 1 - (i / 4) % 6].clone(),
                    2 => prefs[i / 2].clone(),
                    _ => base.order[n - 2 - i % 3].clone(),
                };
                prefs.push(pick);
            }
            let mut fast = base.clone();
            fast.next = next;
            let mut slow = fast.clone();
            prefer_step(
                &mut fast,
                &mut slow,
                &prefs,
                &format!("boundary len={len} next={next}"),
            );
            assert_same_walk(
                &mut fast,
                &mut slow,
                &c,
                &format!("boundary len={len} next={next}"),
            );
        }
    }
}

#[test]
fn duplicate_order_entries_on_the_in_place_path_agree() {
    // h1 occurs 4 times and h2 4 times in the tail; the lists ask for more than
    // that, so the surplus repeats must find nothing left to move.
    let order = [
        "h0", "h1", "h2", "h1", "b", "h3", "h2", "c", "h1", "d", "h2", "e", "h4", "h1", "f", "h2",
        "g", "h5",
    ];
    let pool = [
        "h1", "h2", "h1", "h5", "ghost", "h2", "h4", "h1", "h2", "h1", "h9", "h2", "h1", "h2",
        "h1", "h2", "h1", "h2",
    ];
    for len in [15, 16, 17, 18] {
        for next in [0, 1, 3, 12] {
            let prefs = names(&pool[..len]);
            let mut fast = sweep_with_order(&order, next);
            let mut slow = fast.clone();
            prefer_step(
                &mut fast,
                &mut slow,
                &prefs,
                &format!("dup len={len} next={next}"),
            );
        }
    }
}

#[test]
fn neuron_and_synapse_visits_are_both_in_play() {
    let c = wide_creature(2, 10, "TANH");
    let base = Sweep::new(&c, 3);
    assert!(base.order.iter().any(|v| parse_synapse_key(v).is_some()));
    assert!(base.order.iter().any(|v| parse_synapse_key(v).is_none()));
    let synapse_visit = base
        .order
        .iter()
        .find(|v| parse_synapse_key(v).is_some())
        .cloned()
        .unwrap();
    let neuron_visit = base
        .order
        .iter()
        .find(|v| parse_synapse_key(v).is_none())
        .cloned()
        .unwrap();
    let mut fast = base.clone();
    let mut slow = base.clone();
    let prefs = [synapse_visit, neuron_visit].to_vec();
    assert_eq!(prefer_step(&mut fast, &mut slow, &prefs, "mixed kinds"), 2);
    assert_same_walk(&mut fast, &mut slow, &c, "mixed kinds");
}

#[test]
fn seeded_random_differential_mixes_every_case() {
    const SEEDS: u64 = 48;
    const ITERATIONS: usize = 6;
    const LENGTHS: [usize; 7] = [0, 1, 3, 8, 9, 20, 41];
    for seed in 1..=SEEDS {
        let mut rng = Rng(seed);
        for iteration in 0..ITERATIONS {
            let label = format!("seed {seed} iteration {iteration}");
            let hidden = 1 + rng.below(40);
            let inputs = 1 + rng.below(3);
            let c = wide_creature(inputs, hidden, "TANH");
            let visit_seed = rng.next_u64();
            let base = if rng.below(2) == 0 {
                Sweep::new(&c, visit_seed)
            } else {
                let cfg = OrderingConfig {
                    strategy: Ordering::LowVariance,
                    ..OrderingConfig::default()
                };
                Sweep::with_ordering(&c, &stats_for(&c), visit_seed, cfg)
            };
            let mut fast = base.clone();
            let mut slow = base.clone();
            // Advance the cursor the way a run does, on both.
            if rng.below(2) == 0 {
                let stats = stats_for(&c);
                let size = 1 + rng.below(4);
                let _ = fast.fill_batch(&c, &stats, size);
                let _ = slow.fill_batch(&c, &stats, size);
                assert_eq!(fast, slow, "{label}: cursor advance");
            } else {
                let cursor = rng.below(fast.order.len() + 1);
                fast.next = cursor;
                slow.next = cursor;
            }
            let order = fast.order.clone();
            for _ in 0..2 {
                let len = LENGTHS[rng.below(LENGTHS.len())];
                let prefs = draw_prefs(&mut rng, &order, len);
                prefer_step(&mut fast, &mut slow, &prefs, &format!("{label} len={len}"));
            }
            assert_same_walk(&mut fast, &mut slow, &c, &label);
        }
    }
}

#[test]
fn prior_corpus_preference_agrees_and_walks_the_same() {
    let c = wide_creature(2, 30, "TANH");
    let base = Sweep::new(&c, 11);
    let prior = [
        history(
            "corpus-old",
            vec![
                accepted("h3", 1),
                confirmed("h7", 2e-5, 2),
                accepted("h12", 3),
                accepted("gone-uuid", 4),
                confirmed(&synapse_key("input-0", "h4"), 3e-5, 5),
            ],
        ),
        history(
            "corpus-older",
            vec![accepted("h20", 6), confirmed("h7", 9e-6, 7)],
        ),
    ]
    .concat();
    // h12 is already judged in the corpus in hand, so it is left out.
    let screens = vec![screen_in("h12", "corpus-now")];
    let priority = prior_corpus_priority(&prior, &screens, &c, "corpus-now", 1e-6);
    assert!(!priority.is_empty(), "the producer must name something");

    for cursor in [0, 5, 17] {
        let mut fast = base.clone();
        let mut slow = base.clone();
        fast.next = cursor;
        slow.next = cursor;
        fast.old_corpus_first = fast.prefer(&priority);
        slow.old_corpus_first = prefer_reference(&mut slow, &priority);
        assert_eq!(
            fast.old_corpus_first, slow.old_corpus_first,
            "cursor {cursor}: moved"
        );
        assert_eq!(fast, slow, "cursor {cursor}: whole sweep");
        assert_same_walk(&mut fast, &mut slow, &c, &format!("prior cursor {cursor}"));
    }
}

#[test]
fn prior_corpus_preference_over_sixteen_agrees_and_walks_the_same() {
    // Forty accepted uuids, none checked here, so the producer names more than
    // 16 and `prefer` takes the one-pass path rather than the in-place one.
    let c = wide_creature(2, 60, "TANH");
    let base = Sweep::new(&c, 13);
    let prior = history(
        "corpus-old",
        (0..40)
            .map(|h| accepted(&format!("h{h}"), h as u64))
            .collect(),
    );
    let priority = prior_corpus_priority(&prior, &[], &c, "corpus-now", 1e-6);
    assert!(
        priority.len() > 16,
        "the one-pass path needs more than 16 hints, got {}",
        priority.len()
    );

    for cursor in [0, 9, 40] {
        let mut fast = base.clone();
        let mut slow = base.clone();
        fast.next = cursor;
        slow.next = cursor;
        fast.old_corpus_first = fast.prefer(&priority);
        slow.old_corpus_first = prefer_reference(&mut slow, &priority);
        assert_eq!(
            fast.old_corpus_first, slow.old_corpus_first,
            "cursor {cursor}: moved"
        );
        assert_eq!(fast, slow, "cursor {cursor}: whole sweep");
        assert_same_walk(
            &mut fast,
            &mut slow,
            &c,
            &format!("long prior cursor {cursor}"),
        );
    }
}
