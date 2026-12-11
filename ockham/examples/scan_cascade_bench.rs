//! Benchmark the feasibility scan's stranding-cut build phase on a forest-shaped
//! creature (Issue #321, PR #327 review).
//!
//! Every cut that strands its hidden source takes core's own post-cut
//! components, and each of those is one whole-creature `propose` plus a score
//! build that runs before the first corpus record is read. On a forest most
//! hidden neurons have exactly one outward synapse, so most synapse visits are
//! such cuts. This builds that shape at a chosen size and reports how many
//! hidden neurons have one outward edge (each is a source-stranding cut; cuts
//! that strand a target add to the builds) and how long the scan takes with a
//! one-record corpus, so the corpus pass is negligible and the wall time is the
//! build phase. The scan gives the builds a quarter of its budget
//! (`BUILD_BUDGET_DIVISOR` in `scan.rs`), so give it a budget to see the bound.
//!
//! Usage: `cargo run --release --example scan_cascade_bench -- [HIDDEN] [BUDGET_SECS]`
//! (defaults: 10606 hidden neurons, no deadline). With a budget, a scan still
//! building when it expires is reported as a deadline stop, not a failure.
//!
//! Timings are indicative only and depend on the host; the cut count is exact.

use std::path::Path;
use std::time::{Duration, Instant};

use neat_ai_ockham::cancel::CancelToken;
use neat_ai_ockham::clock::{Clock, SystemClock};
use neat_ai_ockham::corpus::{CorpusInfo, write_bin_file};
use neat_ai_ockham::fixtures::{creature, neuron, synapse, typed_synapse};
use neat_ai_ockham::incumbent::Incumbent;
use neat_ai_ockham::scan::{ScanError, scan_feasibility};
use neat_ai_ockham::signature::MergeIndex;
use neat_ai_ockham::stats::SampleSpec;
use neat_core::CreatureExport;
use neat_core::score::{complexity_penalty, compute_score_components};

const INPUTS: usize = 6;
/// Share of hidden neurons that are `IF` neurons, in hundredths (the issue's 84%).
const IF_PERCENT: usize = 84;

/// Forest-shaped creature: `hidden` hidden neurons, each with five inward
/// edges and one outward edge to a later neuron or the output.
fn forest_creature(hidden: usize) -> CreatureExport {
    let mut neurons = Vec::with_capacity(hidden + 1);
    let mut synapses = Vec::new();
    for h in 0..hidden {
        let uuid = format!("h{h}");
        let is_if = h % 100 < IF_PERCENT;
        neurons.push(neuron(
            "hidden",
            &uuid,
            (h % 7) as f64 * 0.01,
            Some(if is_if { "IF" } else { "TANH" }),
        ));
        for i in 0..5 {
            let from = format!("input-{i}");
            let weight = ((h * 5 + i) % 13) as f64 * 0.05 - 0.3;
            if is_if {
                let kind = match i {
                    0 => "condition",
                    1 | 3 => "positive",
                    _ => "negative",
                };
                synapses.push(typed_synapse(&from, &uuid, weight, kind));
            } else {
                synapses.push(synapse(&from, &uuid, weight));
            }
        }
        // One outward edge each: to a later hidden neuron, else the output.
        let next = h + 1 + h % 7;
        if h % 10 != 0 && next < hidden {
            let to = format!("h{next}");
            if (next % 100) < IF_PERCENT {
                synapses.push(typed_synapse(&uuid, &to, 0.5, "positive"));
            } else {
                synapses.push(synapse(&uuid, &to, 0.5));
            }
        } else {
            synapses.push(synapse(&uuid, "output-0", 1.0 / hidden as f64));
        }
    }
    neurons.push(neuron("output", "output-0", 0.0, Some("IDENTITY")));
    creature(INPUTS, 1, neurons, synapses)
}

fn one_record_corpus(dir: &Path) -> CorpusInfo {
    let inputs: Vec<f32> = (0..INPUTS).map(|i| 0.1 * (i + 1) as f32).collect();
    write_bin_file(&dir.join("0.bin"), &[(inputs, vec![0.5])]).expect("write corpus");
    CorpusInfo {
        identity: "scan-cascade-bench".into(),
        record_count: 1,
        file_count: 1,
        input_count: INPUTS,
        output_count: 1,
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let hidden: usize = args
        .next()
        .map(|a| a.parse().expect("HIDDEN must be a count"))
        .unwrap_or(10_606);
    let budget: Option<u64> = args.next().map(|a| a.parse().expect("BUDGET_SECS"));

    let creature = forest_creature(hidden);
    let mut outward = vec![0usize; creature.neurons.len()];
    let index = |uuid: &str| creature.neurons.iter().position(|n| n.uuid == uuid);
    for s in &creature.synapses {
        if let Some(i) = index(&s.from_uuid) {
            outward[i] += 1;
        }
    }
    let stranding = outward.iter().filter(|&&n| n == 1).count();
    println!(
        "forest creature: {hidden} hidden ({IF_PERCENT}% IF), {} synapses; {stranding} hidden \
         neurons have exactly one outward edge, so at least {stranding} synapse cuts strand their source",
        creature.synapses.len()
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let corpus = one_record_corpus(dir.path());
    let incumbent = Incumbent::from_creature(creature.clone(), "bench").expect("incumbent");
    let stats = neat_ai_ockham::stats::ensure_activation_stats(
        &incumbent,
        dir.path(),
        &corpus,
        dir.path(),
        4096,
        &SampleSpec::full(),
    )
    .expect("activation stats");
    let components = compute_score_components(&creature).expect("components");
    let penalty = complexity_penalty(&components, 0.01);

    let clock = SystemClock;
    let started = Instant::now();
    let deadline = budget.map(|s| started + Duration::from_secs(s));
    let result = scan_feasibility(
        &clock,
        &creature,
        "bench-checksum",
        &stats,
        MergeIndex::empty(),
        dir.path(),
        &corpus,
        0.1,
        penalty,
        Some("MSE"),
        8,
        &[],
        &CancelToken::new(),
        deadline,
    );
    let elapsed = clock.now().duration_since(started);
    match result {
        Ok(outcome) => println!(
            "scan finished in {:.1}s: {} predictions, {} unmodelled ({} by a build beyond the model)",
            elapsed.as_secs_f64(),
            outcome.predictions.len(),
            outcome.unmodeled.len(),
            outcome.cascade_unmodeled.len()
        ),
        Err(ScanError::Deadline) => println!(
            "scan hit its {}s budget after {:.1}s still building stranding cuts",
            budget.unwrap_or(0),
            elapsed.as_secs_f64()
        ),
        Err(e) => panic!("scan failed: {e}"),
    }
}
