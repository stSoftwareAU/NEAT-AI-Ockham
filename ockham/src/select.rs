//! Capped ranking by partial selection (Issue #335).
//!
//! When a ranking is about to be capped, only the best `cap` items need to be
//! ordered: they are chosen by partition, and only those are sorted. Ties keep
//! their original order, so the result matches a stable sort then a truncate.

use std::cmp::Ordering;

/// Shortest list the partial path takes; below it a full sort was as fast or faster (Issue #335 bench).
pub const PARTIAL_MIN_LEN: usize = 64;
/// The partial path runs only when the cap keeps at most `1 / PARTIAL_MAX_KEEP_FRACTION` of the list.
pub const PARTIAL_MAX_KEEP_FRACTION: usize = 4;

/// Sort `items` by `cmp` and keep at most `cap` of them — exactly what
/// `items.sort_by(cmp); items.truncate(cap)` returns, ordinal ties included.
///
/// `comparable` must be false for any item whose key has no total order (a NaN
/// key). Such a list takes the full sort, as it always did.
pub fn sort_capped_by<T>(
    items: &mut Vec<T>,
    cap: Option<usize>,
    cmp: impl Fn(&T, &T) -> Ordering,
    comparable: impl Fn(&T) -> bool,
) {
    let keep = match cap {
        Some(k) if partial_applies(items, k, &comparable) => k,
        _ => {
            items.sort_by(cmp);
            if let Some(k) = cap {
                items.truncate(k);
            }
            return;
        }
    };
    sort_prefix_by_partition(items, keep, cmp);
}

/// Keeps the first `keep` items of a stable sort of `items` by `cmp`, using the
/// partial path with no length or cap guard. Requires `1 <= keep <= items.len()`
/// and `cmp` a total preorder; callers guard both, as `sort_capped_by` does.
pub fn sort_prefix_by_partition<T>(
    items: &mut Vec<T>,
    keep: usize,
    cmp: impl Fn(&T, &T) -> Ordering,
) {
    // The original position breaks every tie, so the order is total and the
    // partitioned prefix sorts to the same sequence a stable sort gives.
    let ord = |a: &(usize, T), b: &(usize, T)| cmp(&a.1, &b.1).then(a.0.cmp(&b.0));
    let mut indexed: Vec<(usize, T)> = items.drain(..).enumerate().collect();
    indexed.select_nth_unstable_by(keep - 1, &ord);
    indexed.truncate(keep);
    indexed.sort_unstable_by(&ord);
    items.extend(indexed.into_iter().map(|(_, t)| t));
}

/// Whether the partial path may run for a cap of `k` over `items`.
fn partial_applies<T>(items: &[T], k: usize, comparable: &impl Fn(&T) -> bool) -> bool {
    k >= 1
        && items.len() >= PARTIAL_MIN_LEN
        && k.saturating_mul(PARTIAL_MAX_KEEP_FRACTION) <= items.len()
        && items.iter().all(comparable)
}
