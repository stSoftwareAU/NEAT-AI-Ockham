//! `Sweep::prefer` as it stood before Issue #334.
//!
//! This is the implementation as it stood before Issue #334, kept only as the
//! differential oracle (`tests/sweep_prefer_differential.rs`) and the baseline
//! for the benchmark (`examples/sweep_prefer_bench.rs`). Nothing in the crate
//! calls it. It is included by path, so it is not a test target of its own.

use neat_ai_ockham::sweep::Sweep;

/// Move still-unvisited `uuids` to the front of the remaining order, the old way.
///
/// One linear `position` and `Vec::remove` per preference, so `O(n·p)`.
pub fn prefer_reference(sweep: &mut Sweep, uuids: &[String]) -> usize {
    if sweep.next >= sweep.order.len() || uuids.is_empty() {
        return 0;
    }
    let mut remaining: Vec<String> = sweep.order.split_off(sweep.next);
    let mut front = Vec::new();
    for u in uuids {
        if let Some(i) = remaining.iter().position(|x| x == u) {
            front.push(remaining.remove(i));
        }
    }
    let moved = front.len();
    sweep.order.extend(front);
    sweep.order.extend(remaining);
    moved
}
