//! Differential tests for `select::sort_capped_by` (Issue #335).
//!
//! The partial path must return exactly what the pre-change `sort_by` then
//! `truncate` returned (`tests/support/capped_rank_reference.rs`). Each case runs
//! both on clones of the same input and compares the whole ordered result:
//! every field, `f64`s by bit pattern, and the original ordinal `tag`.

#[path = "support/capped_rank_reference.rs"]
mod capped_rank_reference;

use std::cmp::Ordering;
use std::fmt::Debug;
use std::panic::{AssertUnwindSafe, catch_unwind};

use capped_rank_reference::{
    Partner, Proposal, Winner, partner_cmp, proposal_cmp, reference_sort_capped, winner_cmp,
};
use neat_ai_ockham::select::{PARTIAL_MAX_KEEP_FRACTION, PARTIAL_MIN_LEN, sort_capped_by};

/// Xorshift64: a tiny seeded generator, so every case repeats on every run.
struct XorShift(u64);

impl XorShift {
    fn new(seed: u64) -> Self {
        // Never zero: xorshift would then produce zeros forever.
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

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

    /// A float in `[-1, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// How the keys in one case are drawn.
#[derive(Clone, Copy, Debug)]
enum Keys {
    /// Four values, so most keys are equal.
    Tiny,
    /// Uniform floats, so almost no keys are equal.
    Wide,
    /// Signed zeros and infinities among the floats.
    Specials,
    /// As `Specials`, with NaN mixed in, which forces the full-sort fallback.
    Nan,
}

const MODES: [Keys; 4] = [Keys::Tiny, Keys::Wide, Keys::Specials, Keys::Nan];
const LENGTHS: [usize; 10] = [
    0,
    1,
    2,
    47,
    48,
    PARTIAL_MIN_LEN - 1,
    PARTIAL_MIN_LEN,
    PARTIAL_MIN_LEN + 1,
    200,
    1000,
];
const SEEDS: u64 = 6;
/// Few survivors and member sets, so equal keys often carry equal tie-breaks.
const SURVIVORS: [&str; 3] = ["s0", "s1", "s2"];
const MEMBER_SETS: [&[&str]; 3] = [&["h1"], &["h1", "h2"], &["h2"]];
const UUIDS: [&str; 3] = ["u0", "u1", "u2"];

fn key(rng: &mut XorShift, mode: Keys) -> f64 {
    match mode {
        Keys::Tiny => [0.5, -0.5, 0.0, -0.0][rng.below(4)],
        Keys::Wide => rng.unit(),
        Keys::Specials => {
            const SPECIAL: [f64; 7] =
                [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, 1.0, -1.0, 0.25];
            if rng.below(3) == 0 {
                rng.unit()
            } else {
                SPECIAL[rng.below(SPECIAL.len())]
            }
        }
        Keys::Nan => {
            if rng.below(6) == 0 {
                f64::NAN
            } else {
                key(rng, Keys::Specials)
            }
        }
    }
}

fn partners(rng: &mut XorShift, n: usize, mode: Keys) -> Vec<Partner> {
    (0..n)
        .map(|tag| Partner {
            correlation: key(rng, mode),
            survivor: SURVIVORS[rng.below(SURVIVORS.len())].to_string(),
            tag,
        })
        .collect()
}

fn proposals(rng: &mut XorShift, n: usize, mode: Keys) -> Vec<Proposal> {
    (0..n)
        .map(|tag| Proposal {
            rank: key(rng, mode),
            members: MEMBER_SETS[rng.below(MEMBER_SETS.len())]
                .iter()
                .map(|m| (*m).to_string())
                .collect(),
            tag,
        })
        .collect()
}

fn winners(rng: &mut XorShift, n: usize, mode: Keys) -> Vec<Winner> {
    (0..n)
        .map(|tag| Winner {
            delta: key(rng, mode),
            uuid: UUIDS[rng.below(UUIDS.len())].to_string(),
            tag,
        })
        .collect()
}

fn partner_view(items: &[Partner]) -> Vec<(u64, String, usize)> {
    items
        .iter()
        .map(|p| (p.correlation.to_bits(), p.survivor.clone(), p.tag))
        .collect()
}

fn proposal_view(items: &[Proposal]) -> Vec<(u64, Vec<String>, usize)> {
    items
        .iter()
        .map(|p| (p.rank.to_bits(), p.members.clone(), p.tag))
        .collect()
}

fn winner_view(items: &[Winner]) -> Vec<(u64, String, usize)> {
    items
        .iter()
        .map(|w| (w.delta.to_bits(), w.uuid.clone(), w.tag))
        .collect()
}

/// Caps that exercise every branch: none, zero, one, the partial boundary and
/// just past it, the full length, and oversized.
fn caps(len: usize) -> Vec<Option<usize>> {
    let quarter = len / PARTIAL_MAX_KEEP_FRACTION;
    let mut caps = vec![
        None,
        Some(0),
        Some(1),
        Some(quarter),
        Some(quarter + 1),
        Some(len),
        Some(len + 5),
    ];
    caps.sort();
    caps.dedup();
    caps
}

/// Run the reference and `sort_capped_by` on clones of `items` and assert they
/// agree. Both may panic (a NaN key can make the std sort panic); then they must
/// panic together, and otherwise return the same ordered list.
fn assert_agrees<T, V>(
    label: &str,
    items: &[T],
    cap: Option<usize>,
    cmp: impl Fn(&T, &T) -> Ordering,
    comparable: impl Fn(&T) -> bool,
    view: impl Fn(&[T]) -> V,
) where
    T: Clone,
    V: PartialEq + Debug,
{
    let expected = catch_unwind(AssertUnwindSafe(|| {
        let mut v = items.to_vec();
        reference_sort_capped(&mut v, cap, &cmp);
        v
    }));
    let actual = catch_unwind(AssertUnwindSafe(|| {
        let mut v = items.to_vec();
        sort_capped_by(&mut v, cap, &cmp, &comparable);
        v
    }));
    match (expected, actual) {
        (Ok(e), Ok(a)) => assert_eq!(view(&a), view(&e), "{label}"),
        (Err(_), Err(_)) => {}
        (e, a) => panic!(
            "{label}: reference panicked: {}, sort_capped_by panicked: {}",
            e.is_err(),
            a.is_err()
        ),
    }
}

#[test]
fn partner_results_match_the_reference() {
    for mode in MODES {
        for len in LENGTHS {
            for seed in 1..=SEEDS {
                let items = partners(&mut XorShift::new(seed), len, mode);
                for cap in caps(len) {
                    let label = format!("{mode:?} len {len} cap {cap:?} seed {seed}");
                    assert_agrees(
                        &label,
                        &items,
                        cap,
                        partner_cmp,
                        |p| !p.correlation.is_nan(),
                        partner_view,
                    );
                }
            }
        }
    }
}

#[test]
fn proposal_results_match_the_reference() {
    for mode in MODES {
        for len in LENGTHS {
            for seed in 1..=SEEDS {
                let items = proposals(&mut XorShift::new(seed), len, mode);
                for cap in caps(len) {
                    let label = format!("{mode:?} len {len} cap {cap:?} seed {seed}");
                    assert_agrees(
                        &label,
                        &items,
                        cap,
                        proposal_cmp,
                        |p| !p.rank.is_nan(),
                        proposal_view,
                    );
                }
            }
        }
    }
}

#[test]
fn winner_results_match_the_reference() {
    for mode in MODES {
        for len in LENGTHS {
            for seed in 1..=SEEDS {
                let items = winners(&mut XorShift::new(seed), len, mode);
                for cap in caps(len) {
                    let label = format!("{mode:?} len {len} cap {cap:?} seed {seed}");
                    assert_agrees(
                        &label,
                        &items,
                        cap,
                        winner_cmp,
                        |w| !w.delta.is_nan(),
                        winner_view,
                    );
                }
            }
        }
    }
}

/// A long list capped to three takes the partial path for real, so its result
/// has to be the reference's, in order, for each comparator shape.
#[test]
fn a_long_list_capped_to_three_matches_the_reference() {
    let mut rng = XorShift::new(7);
    let p = partners(&mut rng, 1000, Keys::Tiny);
    assert_agrees(
        "partner, tiny keys, len 1000, cap 3",
        &p,
        Some(3),
        partner_cmp,
        |x| !x.correlation.is_nan(),
        partner_view,
    );
    let r = proposals(&mut rng, 1000, Keys::Wide);
    assert_agrees(
        "proposal, wide keys, len 1000, cap 3",
        &r,
        Some(3),
        proposal_cmp,
        |x| !x.rank.is_nan(),
        proposal_view,
    );
    let w = winners(&mut rng, 1000, Keys::Specials);
    assert_agrees(
        "winner, specials, len 1000, cap 3",
        &w,
        Some(3),
        winner_cmp,
        |x| !x.delta.is_nan(),
        winner_view,
    );
}
