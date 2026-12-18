//! Benchmark `Sweep::prefer` (Issue #334) against the per-preference scan it
//! replaced (`tests/support/prefer_reference.rs`).
//!
//! Synthetic orders of 100 to 100_000 visits, mixing UUID-like neuron keys and
//! synapse keys, under sixteen preference shapes. Each case reports the wall clock
//! of both implementations, run from identical clones and interleaved, as
//! median, min, max and stddev with the speed-up of the medians. It also reports
//! the allocations and peak live bytes of one call of each. A last section times
//! a whole prior-corpus reorder at about 100K visits.
//!
//! Run with `cargo run --release --example sweep_prefer_bench`. Timings are
//! printed, never asserted. Each case first checks, outside any timed region,
//! that both implementations agree.

#[path = "../tests/support/prefer_reference.rs"]
mod prefer_reference;

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{HashMap, HashSet};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use neat_ai_ockham::fixtures::wide_creature;
use neat_ai_ockham::learnings::{
    HistoricalLearning, LEARNINGS_FORMAT_VERSION, Learning, Outcome, SCREENS_FORMAT_VERSION,
    ScreenOutcomeKind, Screened, prior_corpus_priority,
};
use neat_ai_ockham::sweep::{Sweep, synapse_key};
use neat_core::CreatureExport;
use prefer_reference::prefer_reference;

/// Fewest timed samples per implementation in any case.
const MIN_SAMPLES: usize = 15;
/// Most timed samples per implementation, for the fastest cases.
const MAX_SAMPLES: usize = 200;
/// Wall clock the sample count aims to fill for a fast case, in microseconds.
const TARGET_US: f64 = 50_000.0;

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

fn footprint(run: impl FnOnce() -> usize) -> (usize, Footprint) {
    let base = LIVE.load(Relaxed);
    ALLOCS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    PEAK.store(base, Relaxed);
    let moved = black_box(run());
    let fp = Footprint {
        allocs: ALLOCS.load(Relaxed),
        bytes: BYTES.load(Relaxed),
        peak_over: PEAK.load(Relaxed) - base,
    };
    (moved, fp)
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

fn print_summary(label: &str, s: &Summary) {
    println!(
        "  {label:<10} median {:>12.1} us  min {:>12.1} us  max {:>12.1} us  stddev {:>10.1} us",
        s.median, s.min, s.max, s.stddev
    );
}

/// Small deterministic generator (splitmix64) for the synthetic orders.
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

/// A UUID-shaped neuron key for index `i`.
fn neuron_key(i: usize) -> String {
    format!("{:08x}-0000-4000-8000-{:012x}", i as u32, i)
}

/// `n` visits: every fourth is a synapse key, the rest neuron keys, shuffled.
fn synthetic_order(n: usize, rng: &mut Rng) -> Vec<String> {
    let mut order: Vec<String> = (0..n)
        .map(|i| {
            if i % 4 == 3 {
                synapse_key(&neuron_key(i), &neuron_key(i + 1))
            } else {
                neuron_key(i)
            }
        })
        .collect();
    for i in (1..n).rev() {
        order.swap(i, rng.below(i + 1));
    }
    order
}

/// `k` distinct visits from `order`, in random order.
fn random_hits(rng: &mut Rng, order: &[String], k: usize) -> Vec<String> {
    let mut idx: Vec<usize> = (0..order.len()).collect();
    for i in 0..k {
        let j = i + rng.below(order.len() - i);
        idx.swap(i, j);
    }
    idx[..k].iter().map(|&i| order[i].clone()).collect()
}

/// Half hits, a quarter misses, a quarter repeats of earlier hits.
fn mixed(rng: &mut Rng, order: &[String], len: usize) -> Vec<String> {
    let mut prefs: Vec<String> = Vec::with_capacity(len);
    for i in 0..len {
        let pick = match rng.below(4) {
            0 | 1 => order[rng.below(order.len())].clone(),
            2 => format!("missing-{i}"),
            _ if !prefs.is_empty() => prefs[rng.below(prefs.len())].clone(),
            _ => order[rng.below(order.len())].clone(),
        };
        prefs.push(pick);
    }
    prefs
}

/// The preference shapes for an order of `order.len()` visits.
fn shapes(order: &[String], rng: &mut Rng) -> Vec<(String, Vec<String>)> {
    let n = order.len();
    let tenth = n / 10;
    let mut out = vec![("0 prefs".to_string(), Vec::new())];
    for k in [1, 2, 4, 8, 12, 16, 17, 32, 64] {
        out.push((format!("{k} hits"), random_hits(rng, order, k.min(n))));
    }
    out.push((
        format!("{tenth} hits (n/10)"),
        random_hits(rng, order, tenth),
    ));
    for k in [4, 8, 16] {
        out.push((
            format!("{k} hits near tail end"),
            order[n.saturating_sub(k)..].to_vec(),
        ));
    }
    out.push((
        format!("{tenth} misses (n/10)"),
        (0..tenth).map(|i| format!("missing-{i}")).collect(),
    ));
    out.push((format!("mixed {tenth} (n/10)"), mixed(rng, order, tenth)));
    out
}

/// Time both implementations from identical clones, alternating which runs first.
/// Returns `(reference, new)` samples in microseconds.
fn time_pair(base: &Sweep, prefs: &[String], reps: usize) -> (Vec<f64>, Vec<f64>) {
    let mut old_us = Vec::with_capacity(reps);
    let mut new_us = Vec::with_capacity(reps);
    for rep in 0..reps {
        let mut fast = base.clone();
        let mut slow = base.clone();
        let (f, s) = if rep % 2 == 0 {
            let f = timed(|| fast.prefer(prefs));
            (f, timed(|| prefer_reference(&mut slow, prefs)))
        } else {
            let s = timed(|| prefer_reference(&mut slow, prefs));
            (timed(|| fast.prefer(prefs)), s)
        };
        new_us.push(f);
        old_us.push(s);
    }
    (old_us, new_us)
}

fn run_case(name: &str, base: &Sweep, prefs: &[String]) {
    let mut fast = base.clone();
    let mut slow = base.clone();
    let (moved_new, fp_new) = footprint(|| fast.prefer(prefs));
    let (moved_old, fp_old) = footprint(|| prefer_reference(&mut slow, prefs));
    assert_eq!(moved_new, moved_old, "{name}: moved count");
    assert_eq!(fast, slow, "{name}: whole sweep");

    let mut probe = base.clone();
    let est_us = timed(|| prefer_reference(&mut probe, prefs));
    let reps = ((TARGET_US / est_us.max(1.0)).ceil() as usize).clamp(MIN_SAMPLES, MAX_SAMPLES);
    let (old_us, new_us) = time_pair(base, prefs, reps);
    let old = summarise(old_us);
    let new = summarise(new_us);

    println!(
        "[{:>7} visits] {name}: moved {moved_new}, reps {reps}",
        base.order.len()
    );
    print_summary("reference", &old);
    print_summary("new", &new);
    println!(
        "  speed-up   {:.2}x (reference median / new median)",
        old.median / new.median.max(1e-3)
    );
    println!(
        "  one call   reference {} allocs, {} B allocated, {} B peak over baseline | new {} allocs, {} B allocated, {} B peak over baseline",
        fp_old.allocs,
        fp_old.bytes,
        fp_old.peak_over,
        fp_new.allocs,
        fp_new.bytes,
        fp_new.peak_over
    );
}

fn record(uuid: &str, outcome: Outcome, full_delta: Option<f64>, secs: u64) -> Learning {
    Learning {
        version: LEARNINGS_FORMAT_VERSION,
        scan_block_records: None,
        uuid: uuid.into(),
        kind: "ablation".into(),
        outcome,
        unix_secs: secs,
        host: "bench".into(),
        full_delta,
        group: None,
    }
}

/// Whole prior-corpus reorder: priority build, `prefer`, `prefer_unchecked`.
fn workload() {
    const HIDDEN: usize = 33_000;
    const REPS: usize = 5;
    println!(
        "== prior-corpus reorder (whole workload), wide creature with {HIDDEN} hidden neurons =="
    );
    let c: CreatureExport = wide_creature(1, HIDDEN, "TANH");
    let base = Sweep::new(&c, 9);
    let visits = base.order.len();

    let mut prior: Vec<HistoricalLearning> = Vec::new();
    for h in 0..HIDDEN {
        let uuid = format!("h{h}");
        let learning = if h % 3 == 0 {
            record(&uuid, Outcome::Accepted, None, h as u64)
        } else if h % 7 == 0 {
            record(&uuid, Outcome::Rejected, Some(2e-5), h as u64)
        } else {
            continue;
        };
        prior.push(HistoricalLearning {
            corpus_identity: "corpus-old".into(),
            learning,
        });
    }
    let screens: Vec<Screened> = (0..HIDDEN)
        .step_by(5)
        .map(|h| Screened {
            blocked_reason: None,
            version: SCREENS_FORMAT_VERSION,
            scan_block_records: None,
            uuid: format!("h{h}"),
            kind: "ablation".into(),
            outcome: ScreenOutcomeKind::Loser,
            unix_secs: 1,
            host: "bench".into(),
            corpus_identity: Some("corpus-now".into()),
        })
        .collect();
    let screened: HashSet<String> = base.order.iter().step_by(3).cloned().collect();
    let oldest_first: Vec<String> = base.order.iter().rev().cloned().collect();
    let last_seen: HashMap<String, u64> = base
        .order
        .iter()
        .enumerate()
        .map(|(i, visit)| (visit.clone(), (i % 1_000) as u64))
        .collect();

    // One run of each, outside timing, to check they agree and size the workload.
    let priority = prior_corpus_priority(&prior, &screens, &c, "corpus-now", 1e-6);
    let mut fast = base.clone();
    let mut slow = base.clone();
    let moved_new = fast.prefer(&priority);
    let moved_old = prefer_reference(&mut slow, &priority);
    assert_eq!(moved_new, moved_old, "workload: moved count");
    fast.prefer_unchecked(&screened, &oldest_first, &last_seen);
    slow.prefer_unchecked(&screened, &oldest_first, &last_seen);
    assert_eq!(fast, slow, "workload: whole sweep");
    println!(
        "visits {visits}, prior records {}, priority list {}, moved {moved_new}, reps {REPS}",
        prior.len(),
        priority.len()
    );

    // One complete run of each implementation on a fresh clone, for allocations and peak
    // live bytes. A run is the priority build, `prefer` or `prefer_reference`, then
    // `prefer_unchecked`; the clones are made outside the measured closure.
    let mut fresh_new = base.clone();
    let (_, fp_run_new) = footprint(|| {
        let priority = prior_corpus_priority(&prior, &screens, &c, "corpus-now", 1e-6);
        let moved = fresh_new.prefer(&priority);
        fresh_new.prefer_unchecked(&screened, &oldest_first, &last_seen);
        moved
    });
    let mut fresh_old = base.clone();
    let (_, fp_run_old) = footprint(|| {
        let priority = prior_corpus_priority(&prior, &screens, &c, "corpus-now", 1e-6);
        let moved = prefer_reference(&mut fresh_old, &priority);
        fresh_old.prefer_unchecked(&screened, &oldest_first, &last_seen);
        moved
    });

    // Times the priority build, the `prefer` call alone and the whole reorder; the
    // sweep clone is outside. Returns (build, whole, prefer alone) in microseconds.
    let run = |sweep: &mut Sweep, use_new: bool| -> (f64, f64, f64) {
        let t0 = Instant::now();
        let priority = prior_corpus_priority(&prior, &screens, &c, "corpus-now", 1e-6);
        let t1 = Instant::now();
        let moved = if use_new {
            sweep.prefer(&priority)
        } else {
            prefer_reference(sweep, &priority)
        };
        let t2 = Instant::now();
        sweep.prefer_unchecked(&screened, &oldest_first, &last_seen);
        let t3 = Instant::now();
        black_box(moved);
        (
            (t1 - t0).as_secs_f64() * 1e6,
            (t3 - t0).as_secs_f64() * 1e6,
            (t2 - t1).as_secs_f64() * 1e6,
        )
    };
    let mut old_total = Vec::with_capacity(REPS);
    let mut new_total = Vec::with_capacity(REPS);
    let mut old_alone_us = Vec::with_capacity(REPS);
    let mut new_alone_us = Vec::with_capacity(REPS);
    let mut builder = Vec::with_capacity(2 * REPS);
    for rep in 0..REPS {
        let mut a = base.clone();
        let mut b = base.clone();
        let (new, old) = if rep % 2 == 0 {
            let new = run(&mut a, true);
            let old = run(&mut b, false);
            (new, old)
        } else {
            let old = run(&mut b, false);
            let new = run(&mut a, true);
            (new, old)
        };
        let (new_build, new_time, new_alone) = new;
        let (old_build, old_time, old_alone) = old;
        builder.push(new_build);
        builder.push(old_build);
        new_total.push(new_time);
        old_total.push(old_time);
        new_alone_us.push(new_alone);
        old_alone_us.push(old_alone);
    }
    let old = summarise(old_total);
    let new = summarise(new_total);
    let old_alone = summarise(old_alone_us);
    let new_alone = summarise(new_alone_us);
    let builder = summarise(builder);
    print_summary("reference", &old);
    print_summary("new", &new);
    println!(
        "  speed-up   {:.2}x (whole workload, reference median / new median)",
        old.median / new.median.max(1e-3)
    );
    println!(
        "  prefer alone  reference median {:.1} us",
        old_alone.median
    );
    println!("  prefer alone  new median {:.1} us", new_alone.median);
    println!(
        "  priority build alone (shared by both): median {:.1} us",
        builder.median
    );
    println!(
        "  one run    reference {} allocs, {} B allocated, {} B peak over baseline",
        fp_run_old.allocs, fp_run_old.bytes, fp_run_old.peak_over
    );
    println!(
        "  one run    new {} allocs, {} B allocated, {} B peak over baseline",
        fp_run_new.allocs, fp_run_new.bytes, fp_run_new.peak_over
    );
}

fn main() {
    println!(
        "sweep_prefer_bench: ockham {}, minimum supported Rust {}; record `rustc -V` and the hardware with the results",
        env!("CARGO_PKG_VERSION"),
        env!("CARGO_PKG_RUST_VERSION")
    );
    println!("Timings are informational. Each case first checks both implementations agree.\n");
    let mut rng = Rng(0x334_B3A7);
    let small = wide_creature(2, 4, "TANH");
    for n in [100, 1_000, 10_000, 100_000] {
        let order = synthetic_order(n, &mut rng);
        let mut base = Sweep::new(&small, 1);
        base.order = order;
        base.next = 0;
        println!("== {n} visits ==");
        for (name, prefs) in shapes(&base.order, &mut rng) {
            run_case(&name, &base, &prefs);
        }
        println!();
    }
    workload();
}
