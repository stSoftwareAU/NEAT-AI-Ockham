//! Capped ranking as it stood before Issue #335.
//!
//! This is `sort_by` then `truncate`, the way the three capped sites ran before
//! `select::sort_capped_by`. It is kept only as the differential oracle
//! (`tests/capped_rank_differential.rs`) and the baseline for any benchmark.
//! Nothing in the crate calls it. It is included by path, so it is not a test
//! target of its own.
//!
//! The comparators are the pre-change site closures, verbatim. Each struct
//! carries `tag`, the item's original ordinal, so a test can see which of two
//! equal-keyed items survived a cap.

use std::cmp::Ordering;

/// Sort `items` by `cmp`, then keep at most `cap` of them, the old way.
pub fn reference_sort_capped<T>(
    items: &mut Vec<T>,
    cap: Option<usize>,
    cmp: impl Fn(&T, &T) -> Ordering,
) {
    items.sort_by(cmp);
    if let Some(k) = cap {
        items.truncate(k);
    }
}

/// A merge partner, as `signature::discover` ranks them per removed neuron. That
/// site keeps its full sort; this shape tests the helper on a |corr|-desc key.
#[derive(Debug, Clone, PartialEq)]
pub struct Partner {
    /// Pearson correlation, sign included.
    pub correlation: f64,
    /// Survivor UUID, the tie-break.
    pub survivor: String,
    /// Original ordinal.
    pub tag: usize,
}

/// Strongest `|correlation|` first, survivor UUID as the tie-break.
pub fn partner_cmp(x: &Partner, y: &Partner) -> Ordering {
    y.correlation
        .abs()
        .partial_cmp(&x.correlation.abs())
        .unwrap_or(Ordering::Equal)
        .then_with(|| x.survivor.cmp(&y.survivor))
}

/// A neighbourhood proposal, as `neighbourhood::propose_neighbourhoods` ranks them.
#[derive(Debug, Clone, PartialEq)]
pub struct Proposal {
    /// Ranking key, smallest first.
    pub rank: f64,
    /// Member UUIDs, the tie-break.
    pub members: Vec<String>,
    /// Original ordinal.
    pub tag: usize,
}

/// Smallest `rank` first, members as the tie-break.
pub fn proposal_cmp(a: &Proposal, b: &Proposal) -> Ordering {
    a.rank
        .partial_cmp(&b.rank)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.members.cmp(&b.members))
}

/// A sampled winner, as `promote::evaluate_full` ranks them.
#[derive(Debug, Clone, PartialEq)]
pub struct Winner {
    /// Sample delta, the ranking key.
    pub delta: f64,
    /// Candidate UUID, the tie-break.
    pub uuid: String,
    /// Original ordinal.
    pub tag: usize,
}

/// Largest `delta` first, candidate UUID as the tie-break.
pub fn winner_cmp(a: &Winner, b: &Winner) -> Ordering {
    b.delta
        .partial_cmp(&a.delta)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.uuid.cmp(&b.uuid))
}
