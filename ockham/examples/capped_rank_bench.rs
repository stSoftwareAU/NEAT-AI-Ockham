//! Benchmark the capped rankings that `neat_ai_ockham::select::sort_capped_by`
//! serves (Issue #335) against the `sort_by` then `truncate` they replaced
//! (`tests/support/capped_rank_reference.rs`).
//!
//! Three parts. Part 1 times each comparator shape (partner, proposal, winner)
//! on synthetic lists across sizes and caps. Part 2 times the
//! `run::update_pool` shape (`MAX_CONFIRMED_POOL` = 64) against a forced partial
//! path, which the shipped guard never takes there, to record why that site
//! keeps the old sort. Part 3 times the three enclosing workloads,
//! `neighbourhood::propose_neighbourhoods`, `signature::discover` and
//! `promote::evaluate_full`, as whole calls, and times the ranking step on its
//! own so its share of each whole call is visible. `signature::discover` keeps
//! the full sort; its section records why.
//!
//! Run with `cargo run --release --example capped_rank_bench`. Timings are
//! indicative only, taken on one host's wall clock with a counting allocator in
//! the path. They are never a CI gate: nothing here asserts a speed, and the
//! example only prints. Each case first checks, outside any timed region, that
//! both implementations agree.

#[path = "../tests/support/capped_rank_reference.rs"]
mod capped_rank_reference;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use capped_rank_reference::{
    Partner, Proposal, Winner, partner_cmp, proposal_cmp, reference_sort_capped, winner_cmp,
};
use neat_ai_ockham::clock::SystemClock;
use neat_ai_ockham::config::DEFAULT_MIN_IMPROVEMENT;
use neat_ai_ockham::fixtures::{creature, neuron, synapse, wide_creature};
use neat_ai_ockham::neighbourhood::{NeighbourhoodConfig, propose_neighbourhoods};
use neat_ai_ockham::promote::{FullConfig, evaluate_full};
use neat_ai_ockham::scorer::{DirectoryScorer, ScoreResult, ScorerError, ScorerMode};
use neat_ai_ockham::select::{PARTIAL_MIN_LEN, sort_capped_by, sort_prefix_by_partition};
use neat_ai_ockham::signature::{DiscoveryConfig, discover};
use neat_ai_ockham::stats::{ActivationStats, NeuronProbes, NeuronStats};
use neat_ai_ockham::sweep::{CandidateKind, SampledWinner, SweepCandidate};
use neat_core::CreatureExport;

/// Fewest timed samples per implementation in any synthetic case.
const MIN_SAMPLES: usize = 15;
/// Most timed samples per implementation, for the fastest cases.
const MAX_SAMPLES: usize = 200;
/// Wall clock the sample count aims to fill for a synthetic case, in microseconds.
const TARGET_US: f64 = 50_000.0;
/// Fewest and most samples of a whole enclosing call, which is slower.
const WHOLE_MIN: usize = 5;
const WHOLE_MAX: usize = 30;
/// Wall clock a whole-call case aims to fill, in microseconds.
const WHOLE_TARGET_US: f64 = 2_000_000.0;
/// Seed for the xorshift generator, so every run sees the same fixtures.
const SEED: u64 = 0x335_CA9E_0BAD_5EED;
/// List sizes for part 1: small ones around the partial-path guard, then large ones.
const SIZES: [usize; 8] = [8, 16, 32, 48, 64, 512, 4096, 32_768];

/// Counts every allocation through the system allocator.
struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn live_add(bytes: usize) {
    let live = LIVE.fetch_add(bytes, Relaxed) + bytes;
    PEAK.fetch_max(live, Relaxed);
}

// SAFETY of each call: every method forwards its arguments unchanged to `System`,
// which upholds the `GlobalAlloc` contract; the counters are atomics.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOCS.fetch_add(1, Relaxed);
            BYTES.fetch_add(layout.size(), Relaxed);
            live_add(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        if !new.is_null() {
            ALLOCS.fetch_add(1, Relaxed);
            BYTES.fetch_add(new_size, Relaxed);
            LIVE.fetch_sub(layout.size(), Relaxed);
            live_add(new_size);
        }
        new
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations, cumulative bytes and peak live bytes above the baseline of one call.
struct Footprint {
    allocs: usize,
    bytes: usize,
    peak_over: usize,
}

/// Counts the allocations of one call. Clones the caller makes first are outside it.
fn footprint(run: impl FnOnce() -> usize) -> Footprint {
    let base = LIVE.load(Relaxed);
    ALLOCS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    PEAK.store(base, Relaxed);
    black_box(run());
    Footprint {
        allocs: ALLOCS.load(Relaxed),
        bytes: BYTES.load(Relaxed),
        peak_over: PEAK.load(Relaxed) - base,
    }
}

/// Wall clock of one call, in microseconds.
fn timed(run: impl FnOnce() -> usize) -> f64 {
    let start = Instant::now();
    black_box(run());
    start.elapsed().as_secs_f64() * 1e6
}

struct Summary {
    median: f64,
    min: f64,
    max: f64,
    stddev: f64,
}

fn summarise(mut xs: Vec<f64>) -> Summary {
    xs.sort_by(f64::total_cmp);
    let n = xs.len();
    let median = if n % 2 == 1 {
        xs[n / 2]
    } else {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    };
    let mean = xs.iter().sum::<f64>() / n as f64;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    Summary {
        median,
        min: xs[0],
        max: xs[n - 1],
        stddev: var.sqrt(),
    }
}

fn reps_for(est_us: f64, target_us: f64, min: usize, max: usize) -> usize {
    ((target_us / est_us.max(1.0)).ceil() as usize).clamp(min, max)
}

/// Xorshift64 for the synthetic fixtures; the seed is fixed.
struct XorShift(u64);

impl XorShift {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// A value in `0..n`. `n` must be non-zero.
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

fn shuffle<T>(items: &mut [T], rng: &mut XorShift) {
    for i in (1..items.len()).rev() {
        items.swap(i, rng.below(i + 1));
    }
}

/// A 36-character UUID-shaped key for index `i`.
fn uuid_like(i: usize) -> String {
    format!("{:08x}-0000-4000-8000-{:012x}", i as u32, i)
}

/// Partner keys: |correlation| on a 0.0001 grid over [0.98, 1.0], so exact ties
/// are common, with the sign varied.
fn partners(n: usize, rng: &mut XorShift) -> Vec<Partner> {
    (0..n)
        .map(|tag| {
            let magnitude = 0.98 + rng.below(201) as f64 * 1e-4;
            let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
            Partner {
                correlation: sign * magnitude,
                survivor: uuid_like(tag),
                tag,
            }
        })
        .collect()
}

/// Proposal keys: rank from eight levels, so ties are common, with 1 to 4 members.
fn proposals(n: usize, rng: &mut XorShift) -> Vec<Proposal> {
    (0..n)
        .map(|tag| {
            let rank = 0.05 * (1 + rng.below(8)) as f64;
            let len = 1 + rng.below(4);
            let members = (0..len).map(|_| uuid_like(rng.below(4 * n))).collect();
            Proposal { rank, members, tag }
        })
        .collect()
}

/// Winner keys: deltas on a 0.0001 grid from 1 to 16 steps, so ties are common.
fn winners(n: usize, rng: &mut XorShift) -> Vec<Winner> {
    (0..n)
        .map(|tag| Winner {
            delta: 1e-4 * (1 + rng.below(16)) as f64,
            uuid: uuid_like(tag),
            tag,
        })
        .collect()
}

/// Field-by-field equality, with each `f64` compared by its bits.
trait SameFields {
    fn same_fields(&self, other: &Self) -> bool;
}

impl SameFields for Partner {
    fn same_fields(&self, o: &Self) -> bool {
        self.correlation.to_bits() == o.correlation.to_bits()
            && self.survivor == o.survivor
            && self.tag == o.tag
    }
}

impl SameFields for Proposal {
    fn same_fields(&self, o: &Self) -> bool {
        self.rank.to_bits() == o.rank.to_bits() && self.members == o.members && self.tag == o.tag
    }
}

impl SameFields for Winner {
    fn same_fields(&self, o: &Self) -> bool {
        self.delta.to_bits() == o.delta.to_bits() && self.uuid == o.uuid && self.tag == o.tag
    }
}

/// A comparator site: the pre-change comparator and the guard the shipped call passes.
struct Site<T> {
    cmp: fn(&T, &T) -> Ordering,
    comparable: fn(&T) -> bool,
}

fn partner_site() -> Site<Partner> {
    Site {
        cmp: partner_cmp,
        comparable: |p: &Partner| !p.correlation.is_nan(),
    }
}

fn proposal_site() -> Site<Proposal> {
    Site {
        cmp: proposal_cmp,
        comparable: |p: &Proposal| !p.rank.is_nan(),
    }
}

fn winner_site() -> Site<Winner> {
    Site {
        cmp: winner_cmp,
        comparable: |w: &Winner| !w.delta.is_nan(),
    }
}

/// The reference, `sort_by` then `truncate`, applied to every list.
fn reference_rank<T>(lists: &mut [Vec<T>], cap: Option<usize>, site: &Site<T>) {
    for items in lists.iter_mut() {
        reference_sort_capped(items, cap, site.cmp);
    }
}

/// The shipped call, `sort_capped_by`, applied to every list.
fn new_rank<T>(lists: &mut [Vec<T>], cap: Option<usize>, site: &Site<T>) {
    for items in lists.iter_mut() {
        sort_capped_by(items, cap, site.cmp, site.comparable);
    }
}

/// The shipped partial path, `select::sort_prefix_by_partition`, run on every list
/// with the length and cap guard of `sort_capped_by` left out. Not shipped.
fn forced_partial<T>(lists: &mut [Vec<T>], cap: Option<usize>, site: &Site<T>) {
    let keep = cap.expect("the forced partial path needs a cap");
    for items in lists.iter_mut() {
        sort_prefix_by_partition(items, keep, site.cmp);
    }
}

/// A shipped ranking to time against the reference.
type Shipped<T> = fn(&mut [Vec<T>], Option<usize>, &Site<T>);

fn agree<T: SameFields>(a: &[Vec<T>], b: &[Vec<T>]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.same_fields(q)))
}

/// Both rankings over the same lists: the sample statistics and one-call footprints.
struct Measured {
    reps: usize,
    reference: Summary,
    new: Summary,
    fp_reference: Footprint,
    fp_new: Footprint,
}

/// Checks the two rankings agree, then times them from identical clones, alternating
/// which runs first. Clones are made outside the timed region.
fn measure<T: Clone + SameFields>(
    label: &str,
    lists: &[Vec<T>],
    cap: Option<usize>,
    site: &Site<T>,
    shipped: Shipped<T>,
) -> Measured {
    let mut want = lists.to_vec();
    reference_rank(&mut want, cap, site);
    let mut got = lists.to_vec();
    shipped(&mut got, cap, site);
    assert!(
        agree(&want, &got),
        "{label}: the reference and the new ranking disagree"
    );

    let mut for_ref = lists.to_vec();
    let fp_reference = footprint(|| {
        reference_rank(&mut for_ref, cap, site);
        for_ref.len()
    });
    let mut for_new = lists.to_vec();
    let fp_new = footprint(|| {
        shipped(&mut for_new, cap, site);
        for_new.len()
    });

    let mut probe = lists.to_vec();
    let est = timed(|| {
        reference_rank(&mut probe, cap, site);
        probe.len()
    });
    let reps = reps_for(est, TARGET_US, MIN_SAMPLES, MAX_SAMPLES);
    let mut reference_us = Vec::with_capacity(reps);
    let mut new_us = Vec::with_capacity(reps);
    for rep in 0..reps {
        let mut a = lists.to_vec();
        let mut b = lists.to_vec();
        let (r, n) = if rep % 2 == 0 {
            let r = timed(|| {
                reference_rank(&mut a, cap, site);
                a.len()
            });
            let n = timed(|| {
                shipped(&mut b, cap, site);
                b.len()
            });
            (r, n)
        } else {
            let n = timed(|| {
                shipped(&mut b, cap, site);
                b.len()
            });
            let r = timed(|| {
                reference_rank(&mut a, cap, site);
                a.len()
            });
            (r, n)
        };
        reference_us.push(r);
        new_us.push(n);
    }
    Measured {
        reps,
        reference: summarise(reference_us),
        new: summarise(new_us),
        fp_reference,
        fp_new,
    }
}

fn print_measured(label: &str, new_name: &str, m: &Measured) {
    let (r, n) = (&m.reference, &m.new);
    println!(
        "{label} reps {:>3} | reference median {:>11.2} min {:>11.2} max {:>11.2} sd {:>10.2} | {new_name} median {:>11.2} min {:>11.2} max {:>11.2} sd {:>10.2} | speed-up {:>6.2}x",
        m.reps,
        r.median,
        r.min,
        r.max,
        r.stddev,
        n.median,
        n.min,
        n.max,
        n.stddev,
        r.median / n.median.max(1e-3)
    );
    println!(
        "    one call: reference {} allocs, {} B allocated, {} B peak over baseline | {new_name} {} allocs, {} B allocated, {} B peak over baseline",
        m.fp_reference.allocs,
        m.fp_reference.bytes,
        m.fp_reference.peak_over,
        m.fp_new.allocs,
        m.fp_new.bytes,
        m.fp_new.peak_over
    );
}

/// Prints a whole call's timing and the allocations of one call, on one line.
fn print_whole(label: &str, reps: usize, s: &Summary, fp: &Footprint) {
    println!(
        "{label} reps {reps:>3} | median {:>12.2} min {:>12.2} max {:>12.2} sd {:>10.2} (us) | one call: {} allocs, {} B allocated, {} B peak over baseline",
        s.median, s.min, s.max, s.stddev, fp.allocs, fp.bytes, fp.peak_over
    );
}

/// Times a whole call and counts one call's allocations. A single timed probe
/// call sets the sample count.
fn time_whole(run: impl Fn() -> usize) -> (usize, Summary, Footprint) {
    let est = timed(&run);
    let reps = reps_for(est, WHOLE_TARGET_US, WHOLE_MIN, WHOLE_MAX);
    let fp = footprint(&run);
    let samples = (0..reps).map(|_| timed(&run)).collect();
    (reps, summarise(samples), fp)
}

/// The implied whole call: the measured call with the shipped ranking's median
/// swapped for the reference's.
fn implied_whole(whole: &Summary, m: &Measured) -> f64 {
    whole.median - m.new.median + m.reference.median
}

/// The ranking step's share of a whole call. The reference share is of the implied
/// call, the new share of the measured one.
fn print_share(whole: &Summary, m: &Measured) {
    let (r, n) = (m.reference.median, m.new.median);
    let implied = implied_whole(whole, m);
    println!(
        "    ranking share of the whole call: reference {:.3}% of an implied {:.2} us, new {:.3}% of the measured {:.2} us",
        100.0 * r / implied,
        implied,
        100.0 * n / whole.median,
        whole.median
    );
}

/// The saving the shipped ranking makes over the reference, on the implied call.
fn print_saving(whole: &Summary, m: &Measured) {
    let (r, n) = (m.reference.median, m.new.median);
    let implied = implied_whole(whole, m);
    println!(
        "    implied end-to-end saving: {:.2} us, {:.3}% of the whole call (reference-based)",
        r - n,
        100.0 * (r - n) / implied
    );
}

fn cap_label(cap: Option<usize>, size: usize) -> String {
    match cap {
        None => "none".to_string(),
        Some(k) if k == size => format!("{k} (full)"),
        Some(k) => k.to_string(),
    }
}

/// Caps 1, 3, 8 and 64 below the size, the size over four, the full size, and none.
fn caps_for(size: usize) -> Vec<Option<usize>> {
    let mut caps: Vec<usize> = [1, 3, 8, 64].into_iter().filter(|&k| k < size).collect();
    caps.push(size / 4);
    caps.push(size);
    caps.sort_unstable();
    caps.dedup();
    let mut out: Vec<Option<usize>> = caps.into_iter().map(Some).collect();
    out.push(None);
    out
}

fn one_shape<T: Clone + SameFields>(
    name: &str,
    make: fn(usize, &mut XorShift) -> Vec<T>,
    site: &Site<T>,
    rng: &mut XorShift,
) {
    for size in SIZES {
        let base = make(size, rng);
        for cap in caps_for(size) {
            let label = format!("{name:<8} n={size:<6} cap={:<10}", cap_label(cap, size));
            let m = measure(&label, std::slice::from_ref(&base), cap, site, new_rank);
            print_measured(&label, "new", &m);
        }
    }
}

fn section_one(rng: &mut XorShift) {
    println!(
        "== 1. per-site ranking on synthetic lists (times in us; speed-up = reference median / new median) =="
    );
    one_shape("partner", partners, &partner_site(), rng);
    one_shape("proposal", proposals, &proposal_site(), rng);
    one_shape("winner", winners, &winner_site(), rng);
    println!();
}

fn section_two(rng: &mut XorShift) {
    println!(
        "== 2. pool shape, run::update_pool (MAX_CONFIRMED_POOL = 64, left on the old sort) =="
    );
    println!(
        "    sort_capped_by never takes the partial path here (64 * 4 > len), so the shipped call is the reference path."
    );
    println!("    The row below times the reference against a forced partial path, not shipped.");
    for extra in [1, 8, 32] {
        let n = 64 + extra;
        let base = winners(n, rng);
        let label = format!("pool n={n:<3} cap=64 (forced partial, not shipped)");
        let m = measure(
            &label,
            std::slice::from_ref(&base),
            Some(64),
            &winner_site(),
            forced_partial,
        );
        print_measured(&label, "forced", &m);
    }
    println!();
}

fn cfg_with(max_proposals: usize) -> NeighbourhoodConfig {
    NeighbourhoodConfig {
        max_proposals,
        ..NeighbourhoodConfig::default()
    }
}

/// `chains` disjoint three-neuron chains, as the `neighbourhood` test builds them,
/// with a stats table whose effects repeat over four levels.
fn chain_fixture(chains: usize) -> (CreatureExport, ActivationStats) {
    let mut neurons = Vec::new();
    let mut synapses = Vec::new();
    for c in 0..chains {
        let (a, b, t) = (format!("a{c:05}"), format!("b{c:05}"), format!("t{c:05}"));
        for u in [&a, &b, &t] {
            neurons.push(neuron("hidden", u, 0.0, Some("TANH")));
        }
        synapses.push(synapse("input-0", &a, 1.0));
        synapses.push(synapse(&a, &b, 1.0));
        synapses.push(synapse(&b, &t, 1.0));
        synapses.push(synapse(&t, "output-0", 0.01));
    }
    neurons.push(neuron("output", "output-0", 0.0, Some("IDENTITY")));
    let net = creature(1, 1, neurons, synapses);
    let stats = ActivationStats {
        neurons: net
            .neurons
            .iter()
            .enumerate()
            .filter(|(_, n)| n.neuron_type == "hidden")
            .map(|(i, n)| {
                let mean_abs = 0.05 * ((n.uuid[1..].parse::<usize>().unwrap() % 4) + 1) as f64;
                NeuronStats {
                    uuid: n.uuid.clone(),
                    neuron_index: i,
                    count: 10,
                    mean: mean_abs,
                    variance: 0.0,
                    std_dev: 0.0,
                    mean_abs,
                    min: 0.0,
                    max: mean_abs,
                }
            })
            .collect(),
        ..ActivationStats::empty()
    };
    (net, stats)
}

fn section_three_neighbourhood(rng: &mut XorShift) {
    println!("== 3a. neighbourhood::propose_neighbourhoods (whole call, then the ranking step) ==");
    let cap = NeighbourhoodConfig::default().max_proposals;
    for chains in [200, 2_000] {
        let (net, stats) = chain_fixture(chains);
        let all = propose_neighbourhoods(&net, &stats, cfg_with(usize::MAX));
        let kept = propose_neighbourhoods(&net, &stats, cfg_with(cap)).len();
        println!(
            "chains {chains}: {} proposals in full, {kept} kept with max_proposals {cap}",
            all.len()
        );
        let (reps_c, whole_c, fp_c) =
            time_whole(|| propose_neighbourhoods(&net, &stats, cfg_with(cap)).len());
        print_whole(
            &format!("  whole call, max_proposals {cap}"),
            reps_c,
            &whole_c,
            &fp_c,
        );
        let (reps_u, whole_u, fp_u) =
            time_whole(|| propose_neighbourhoods(&net, &stats, cfg_with(usize::MAX)).len());
        print_whole(
            "  whole call, max_proposals MAX (full sort)",
            reps_u,
            &whole_u,
            &fp_u,
        );

        let mut list: Vec<Proposal> = all
            .iter()
            .enumerate()
            .map(|(tag, n)| Proposal {
                rank: n.rank,
                members: n.members.clone(),
                tag,
            })
            .collect();
        shuffle(&mut list, rng);
        let label = format!(
            "  ranking step, {} proposals (shuffled), cap {cap}",
            list.len()
        );
        let m = measure(
            &label,
            std::slice::from_ref(&list),
            Some(cap),
            &proposal_site(),
            new_rank,
        );
        print_measured(&label, "new", &m);
        print_share(&whole_c, &m);
        print_saving(&whole_c, &m);
    }
    println!();
}

/// Sampled activation stats with one probe per neuron. Neurons in the same
/// phase class (`i % 17`) share a signature, so buckets form.
fn probe_fixture(neurons: usize) -> ActivationStats {
    let probes = (0..neurons)
        .map(|i| NeuronProbes {
            uuid: uuid_like(i),
            values: (0..32)
                .map(|k| (((k + i % 17) % 17) as f32) - 8.0)
                .collect(),
        })
        .collect();
    ActivationStats {
        probes,
        ..ActivationStats::empty()
    }
}

fn section_three_signature(rng: &mut XorShift) {
    println!(
        "== 3b. signature::discover (stays on the full sort; shows why: partner lists stay under the {PARTIAL_MIN_LEN}-item guard) =="
    );
    let default_cfg = DiscoveryConfig::default();
    let cap = default_cfg.max_partners;
    for neurons in [200, 1_000] {
        let stats = probe_fixture(neurons);
        // Every removed neuron's partners, uncapped, as the shipped ranking would see them.
        let index = discover(
            &stats,
            DiscoveryConfig {
                max_partners: usize::MAX,
                ..default_cfg
            },
        );
        let mut by_removed: BTreeMap<String, Vec<Partner>> = BTreeMap::new();
        for p in index.proposals() {
            by_removed
                .entry(p.removed_uuid.clone())
                .or_default()
                .push(Partner {
                    correlation: p.correlation,
                    survivor: p.survivor_uuid.clone(),
                    tag: 0,
                });
        }
        let lists: Vec<Vec<Partner>> = by_removed
            .into_values()
            .map(|mut list| {
                list.sort_by(|a, b| a.survivor.cmp(&b.survivor));
                shuffle(&mut list, rng);
                for (tag, p) in list.iter_mut().enumerate() {
                    p.tag = tag;
                }
                list
            })
            .collect();
        let total: usize = lists.iter().map(Vec::len).sum();
        let longest = lists.iter().map(Vec::len).max().unwrap_or(0);
        let at_guard = lists.iter().filter(|l| l.len() >= PARTIAL_MIN_LEN).count();
        println!(
            "neurons {neurons}: {} removed neurons with partners, {total} partners in full, longest list {longest}, lists of {PARTIAL_MIN_LEN} or more {at_guard}",
            lists.len()
        );
        let (reps_w, whole, fp_w) = time_whole(|| discover(&stats, default_cfg).proposals().len());
        print_whole(
            &format!("  whole call, default config (max_partners {cap}, full sort)"),
            reps_w,
            &whole,
            &fp_w,
        );
        // The shipped call is the full sort here, so this row is not a saving from the change.
        let label = format!("  ranking step, all lists on the full sort (cap {cap})");
        let m = measure(&label, &lists, Some(cap), &partner_site(), new_rank);
        print_measured(&label, "new", &m);
        print_share(&whole, &m);
    }
    println!();
}

/// A stub scorer: every creature file in the cohort directory gets a fixed score
/// from its stem. It stands in for the external scorer, whose cost is outside
/// this benchmark.
struct StubScorer;

impl DirectoryScorer for StubScorer {
    fn score_directory(
        &self,
        creature_dir: &Path,
        _training_dir: &Path,
        _mode: ScorerMode,
    ) -> Result<BTreeMap<String, ScoreResult>, ScorerError> {
        let mut out = BTreeMap::new();
        for entry in std::fs::read_dir(creature_dir).expect("read the cohort directory") {
            let path = entry.expect("read a cohort entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let bucket = stem.bytes().map(u64::from).sum::<u64>() % 97;
            out.insert(
                stem.to_string(),
                ScoreResult {
                    score: 0.5 + bucket as f64 * 1e-3,
                    error: 0.0,
                    complexity_penalty: 0.0,
                    record_count: 1,
                    sample_rate: None,
                    gpu_backend: None,
                    cost_name: None,
                    time_taken: 0.0,
                },
            );
        }
        Ok(out)
    }

    fn identity(&self) -> String {
        "capped-rank-bench stub scorer".to_string()
    }
}

fn section_three_promote(rng: &mut XorShift) {
    println!(
        "== 3c. promote::evaluate_full (200 sampled winners, stub scorer, files written to a temp dir) =="
    );
    let incumbent = wide_creature(2, 200, "TANH");
    let hidden: Vec<String> = incumbent
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "hidden")
        .map(|n| n.uuid.clone())
        .collect();
    // Each candidate carries the incumbent as its creature; the stub scorer reads only file stems.
    let sampled: Vec<SampledWinner> = hidden
        .iter()
        .enumerate()
        .map(|(i, uuid)| SampledWinner {
            candidate: SweepCandidate {
                uuid: uuid.clone(),
                members: vec![uuid.clone()],
                permutation_index: 0,
                kind: CandidateKind::Ablation,
                merged_with: None,
                from_uuid: None,
                to_uuid: None,
                weight: None,
                prune: None,
                range_product: None,
                stem: format!("cand-{i:04}"),
                creature: incumbent.clone(),
            },
            score: 0.5,
            baseline_score: 0.5,
            delta: 1e-4 * (1 + rng.below(16)) as f64,
        })
        .collect();
    let stats = ActivationStats::empty();
    let root = std::env::temp_dir().join(format!("capped-rank-bench-{}", std::process::id()));
    let cap = 8;
    let run = |max_individuals: Option<usize>, tag: &str| -> usize {
        let dir = root.join(tag);
        let mut cfg = FullConfig::new(DEFAULT_MIN_IMPROVEMENT, &dir, None);
        cfg.max_individuals = max_individuals;
        let outcome = evaluate_full(
            &SystemClock,
            &StubScorer,
            &root,
            &incumbent,
            &stats,
            &sampled,
            cfg,
        )
        .expect("evaluate_full with the stub scorer");
        outcome.entries()
    };
    let entries_uncapped = run(None, "uncapped");
    let entries_capped = run(Some(cap), "capped");
    println!(
        "{} sampled winners; cohort entries: max_individuals MAX {entries_uncapped}, max_individuals {cap} {entries_capped}",
        sampled.len()
    );
    let (reps_u, whole_u, fp_u) = time_whole(|| run(None, "uncapped"));
    print_whole("  whole call, max_individuals MAX", reps_u, &whole_u, &fp_u);
    let (reps_c, whole_c, fp_c) = time_whole(|| run(Some(cap), "capped"));
    print_whole(
        &format!("  whole call, max_individuals {cap}"),
        reps_c,
        &whole_c,
        &fp_c,
    );

    let mut list: Vec<Winner> = sampled
        .iter()
        .enumerate()
        .map(|(tag, w)| Winner {
            delta: w.delta,
            uuid: w.candidate.uuid.clone(),
            tag,
        })
        .collect();
    shuffle(&mut list, rng);
    let label = format!(
        "  ranking step, {} winners (shuffled), cap {cap}",
        list.len()
    );
    let m = measure(
        &label,
        std::slice::from_ref(&list),
        Some(cap),
        &winner_site(),
        new_rank,
    );
    print_measured(&label, "new", &m);
    print_share(&whole_c, &m);
    print_saving(&whole_c, &m);
    let _ = std::fs::remove_dir_all(&root);
    println!();
}

fn main() {
    println!(
        "capped_rank_bench: ockham {}, Issue #335 (select::sort_capped_by)",
        env!("CARGO_PKG_VERSION")
    );
    println!(
        "host: arch {}, os {}, available parallelism {}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        std::thread::available_parallelism().map_or(0, |n| n.get())
    );
    println!(
        "note: rustc is not available at runtime; record `rustc -V` and the hardware with the results."
    );
    println!(
        "Timings are indicative only and never a CI gate. Each case first checks both implementations agree.\n"
    );
    let mut rng = XorShift(SEED);
    section_one(&mut rng);
    section_two(&mut rng);
    println!(
        "== 3. enclosing workloads (whole call, then the ranking step on an equivalent list) =="
    );
    section_three_neighbourhood(&mut rng);
    section_three_signature(&mut rng);
    section_three_promote(&mut rng);
}
