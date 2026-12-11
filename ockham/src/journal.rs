//! Append-only `experiments.jsonl` journal (Issue #8).
//!
//! Every line is one JSON object with a `record` discriminator. Lines are
//! written with a single `write_all` of the complete line so an interrupted
//! run leaves a valid prefix.

use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::incumbent::now_unix;
use crate::ordering::Ordering;

/// One journal event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "camelCase")]
pub enum Event {
    /// Run started after the baseline gate.
    Start {
        /// Effective RNG seed.
        seed: u64,
        /// Named candidate ordering (Issue #11). Older journals read `random`.
        #[serde(default)]
        ordering: Ordering,
        /// Fraction of sweep slots reserved for the random control.
        #[serde(default)]
        ordering_random_quota: f64,
        /// Permutation identity, hashed **before** any coverage reorder.
        permutation_identity: String,
        /// Whether unchecked-first selection reordered the sweep (Issue #38).
        #[serde(default)]
        unchecked_first: bool,
        /// How many neurons old-corpus verdicts moved to the front (Issue #88).
        ///
        /// Beside `unchecked_first` for the same reason: both reorder the sweep
        /// after `permutation_identity` is hashed, so a run whose order they
        /// changed is only reconstructable if the journal says so. `0` on a run
        /// with the priority off, no cache, or nothing left to prioritise.
        #[serde(default)]
        old_corpus_first: usize,
        /// Synapse visits the run dropped before walking the sweep (Issue #135).
        ///
        /// Beside the two above for the same reason: the seeded pool holds a
        /// visit per ordinary synapse and `permutation_identity` covers all of
        /// them, so a run that walked only the neuron half is reconstructable
        /// only if the journal says how many it put aside. `0` on every run
        /// since #138, which walks the edge half of the pool like any other
        /// visit; a non-zero figure names a journal written before it.
        #[serde(default)]
        synapse_visits_deferred: usize,
        /// Hidden neurons on the opening incumbent.
        hidden: usize,
        /// Synapses on the opening incumbent.
        #[serde(default)]
        synapses: usize,
        /// Opening authoritative score.
        opening_score: f64,
    },
    /// One sweep batch was generated.
    Batch {
        /// Batch index (0-based).
        batch: u64,
        /// Valid candidates emitted.
        candidates: usize,
        /// Visits skipped.
        skipped: usize,
        /// Remaining unvisited hidden neurons.
        remaining: usize,
    },
    /// The sweep ran out of neurons and was rebuilt (Issue #77).
    ///
    /// A run that has visited every hidden neuron restarts its sweep rather
    /// than idling to the deadline, so this is a normal, meaningful step in the
    /// fleet history: it says the creature was screened end to end and the run
    /// rolled into re-screening the stalest neurons.
    SweepRestart {
        /// How many times the sweep has been rebuilt this run (1-based).
        restarts: u64,
        /// Hidden neurons the fresh sweep will visit.
        hidden: usize,
        /// Distinct UUIDs this run had newly screened when it restarted.
        newly_screened: usize,
    },
    /// One feasibility scan over the incumbent (Issue #321).
    ///
    /// Written once per incumbent the scan covers: predictions for every
    /// eligible visit, what it cost, and how well it back-tested against the
    /// learnings cache. A scan that fails ends the run with its error and
    /// writes no event. The one scan that is skipped instead is a post-accept
    /// re-scan that does not fit the remaining budget: that incumbent writes no
    /// event either, and the run continues on the sampled sweep alone, with a
    /// warning.
    Scan {
        /// Visits the scan predicted a Δ for.
        predicted: usize,
        /// Visits the scan could not model (merge-eligible, blocked).
        unmodeled: usize,
        /// Visits whose prediction clears `--min-improvement`.
        promising: usize,
        /// Records the scan read.
        records: u64,
        /// The activation-cache block size the scan ran with
        /// (`--scan-block-records`, Issue #321 attribution).
        #[serde(default)]
        block_records: usize,
        /// Scan wall time (ms).
        ms: u64,
        /// Baseline error the scan's own forward pass measured.
        baseline_error: f64,
        /// Back-test rows matched against recorded verdicts.
        back_test_rows: usize,
        /// Back-test mean absolute gap.
        back_test_gap: f64,
        /// Back-test AUC (`0.5` when a class is missing).
        back_test_auc: f64,
    },
    /// Sampled screen result.
    Screen {
        /// Sampled winners promoted to full scoring.
        winners: usize,
        /// Sampled losers.
        losers: usize,
        /// Screen wall time (ms).
        ms: u64,
    },
    /// One rung of the progressive screening ladder (Issue #104).
    ///
    /// Written per stage, and only when the ladder is progressive: the
    /// fixed-rate control is fully described by [`Self::Screen`], and a second
    /// record per batch saying the same thing would inflate every existing
    /// journal for nothing. What the ladder costs and what it decided cannot be
    /// read off `screen` alone — the whole claim is that a rejected candidate
    /// stopped after a small fraction of the corpus, and only `recordsScored`
    /// can settle that.
    ScreenStage {
        /// Batch index (0-based).
        batch: u64,
        /// Position in the ladder (0-based).
        stage: usize,
        /// Sample rate this stage scored at.
        rate: f64,
        /// Deterministic sample phase.
        phase: u64,
        /// Candidates that entered the stage.
        entered: usize,
        /// Candidates the stage rejected.
        rejected: usize,
        /// Candidates carried on, or promoted by the final stage.
        promoted: usize,
        /// Records read across the cohort, incumbent included.
        records_scored: u64,
        /// Mean sampled Δ over the candidates that entered.
        mean_delta: f64,
        /// Scorer wall time (ms).
        ms: u64,
        /// What survivors did: `carried` or `promoted`.
        outcome: String,
    },
    /// Screen-coverage records filed for one batch (Issue #36).
    ///
    /// A sibling of [`Self::Screen`] rather than a field on it: coverage is
    /// also filed when screening is disabled, and `screen` must keep counting
    /// only real sampled scorer calls.
    Screened {
        /// Batch index (0-based).
        batch: u64,
        /// Screen-coverage records filed for this batch.
        screened: usize,
    },
    /// The screening a run did after a replay accept ended its search (#91).
    ///
    /// A search accept opens no tail — since Issue #96 it restarts the sweep
    /// and the search runs on. The run's `stop` reason names the replay accept,
    /// because that is what ended the search — so without this record the journal could not tell a tail that
    /// ran out of wall clock from one that ran out of experiments or found a
    /// whole pass proposing nothing. A stop reason that answers three questions
    /// with one word is how a plateau hides (#77).
    CoverageTail {
        /// Screening batches the tail completed.
        batches: u64,
        /// Candidates the tail put through the sampled screen.
        screened: usize,
        /// Distinct UUIDs newly checked by the end of the tail.
        newly_checked: usize,
        /// What ended the tail: `timeout`, `max-experiments`, `no-candidates`,
        /// `cancelled`, `scorer-failures`, or `no-hidden`.
        ended: String,
    },
    /// Screening coverage over the incumbent at the end of a run (Issue #37).
    ///
    /// Written only when a learnings dir is configured: without the screen
    /// store there is no coverage state, and `checked: 0` would be a lie
    /// rather than a measurement.
    Coverage {
        /// Hidden neurons on the final incumbent.
        hidden: usize,
        /// Hidden neurons carrying tags, screened like any other (#87).
        #[serde(default)]
        tagged: usize,
        /// Visits Ockham may try — hidden neurons plus synapses (#74, #137).
        checkable: usize,
        /// Visit keys with at least one screen record.
        checked: usize,
        /// Synapse visits on the final incumbent, one per ordered pair (#137).
        ///
        /// `#[serde(default)]` so a journal written before #137 still reads, as
        /// no synapse visits — which is the population those runs counted.
        #[serde(default)]
        synapses: usize,
        /// Synapse visits with at least one screen record (Issue #137).
        #[serde(default)]
        synapses_checked: usize,
        /// Checked UUIDs the razor could never propose a cut for (#93).
        #[serde(default)]
        blocked: usize,
        /// That total split by reason code (Issue #103).
        ///
        /// Journalled per run and per epoch, so the blocked population can be
        /// inspected across epochs from the append-only journal alone rather
        /// than only in the run that happened to be watched. `#[serde(default)]`
        /// so a journal written before #103 still reads, as no reasons.
        #[serde(default)]
        blocked_by_reason: crate::blocked::BlockedBreakdown,
        /// Hidden neurons removed this run.
        #[serde(default)]
        cut: usize,
        /// Corpus identity these figures were measured against (Issue #100).
        ///
        /// The screening epoch: coverage is only authoritative for the corpus
        /// it was measured against, so a reader of two runs' journals can tell
        /// a fresh epoch from a collapse in coverage. `report` needs no change
        /// to carry it — it reports the latest coverage snapshot, which is the
        /// current epoch's by construction. `None` on records written before
        /// this field existed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        corpus_identity: Option<String>,
        /// Complete sweeps over the creature, and the pass in progress (#140).
        ///
        /// Journalled beside the unique-coverage figures rather than inside
        /// them, so `report` reads the same counters `coverage.json` carries
        /// and the two surfaces cannot disagree about which pass a run was on.
        /// `None` on a record written before this field existed.
        ///
        /// Boxed for the same reason as `throughput` below: serde sees through
        /// the box, so the written line is unchanged.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        passes: Option<Box<crate::coverage::Passes>>,
        /// Screening throughput, its funnel and the rescan ETAs (Issue #162).
        ///
        /// Journalled beside the coverage figures for the same reason the pass
        /// counters are: `report` reads the snapshot `coverage.json` carries,
        /// so the two surfaces cannot disagree about a rate. `None` on a record
        /// written before this field existed.
        ///
        /// Boxed so one wide record cannot set the size of every event in the
        /// append-only journal: serde sees straight through the box, so the
        /// written line is unchanged.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        throughput: Option<Box<crate::throughput::Throughput>>,
    },
    /// Full-corpus cohort result.
    Full {
        /// Individuals scored.
        individuals: usize,
        /// Bundles scored.
        bundles: usize,
        /// Structural neighbourhood group candidates scored (Issue #108).
        ///
        /// `#[serde(default)]` so a journal written before groups existed still
        /// reads, as none — which is what those runs scored.
        #[serde(default)]
        groups: usize,
        /// Whether a local winner was selected.
        accepted: bool,
        /// Winner score when accepted.
        #[serde(skip_serializing_if = "Option::is_none")]
        score: Option<f64>,
        /// Winner Δ vs the same-call incumbent.
        #[serde(skip_serializing_if = "Option::is_none")]
        delta: Option<f64>,
        /// Neurons cut by the accepted winner (`0` when nothing was accepted).
        #[serde(default)]
        cuts: usize,
        /// Milliseconds from the first sweep batch to this cohort result.
        #[serde(default)]
        elapsed_ms: u64,
    },
    /// What the exact structural cleanup pre-pass removed (Issue #110).
    ///
    /// Written once, before the first sampled screen, and only when the
    /// pre-pass changed the creature. Every rewrite behind it is provably
    /// behaviour-preserving, so this structure left the creature without
    /// spending a candidate or full score on it — which is exactly why it is
    /// journalled apart from the accepts.
    ExactCleanup {
        /// Hidden neurons before the pre-pass.
        hidden_before: usize,
        /// Hidden neurons after it.
        hidden_after: usize,
        /// Synapses before the pre-pass.
        synapses_before: usize,
        /// Synapses after it.
        synapses_after: usize,
        /// Growth units it saved.
        growth_units_saved: f64,
        /// Rule-loop passes to the fixed point.
        passes: usize,
        /// `rule=applications` pairs, in rule order.
        rules: Vec<(String, usize)>,
        /// Wall time (ms).
        ms: u64,
    },
    /// Estimated versus actual structural saving of an accepted cut (#106).
    ///
    /// The cascade dry-run predicts, from topology alone, what an ablation of
    /// these neurons would remove; this is what the accepted creature actually
    /// shed. Written on every accept, whatever ordering the run used, so the
    /// prediction is audited against the outcome instead of being trusted — a
    /// signal that drifts from what the razor really removes is a signal to
    /// stop paying for.
    Cascade {
        /// Cohort kind of the accepted winner: `individual`, `bundle` or
        /// `group` (Issue #108).
        ///
        /// A bundle removes structure several cuts share, so its prediction and
        /// its outcome compose differently from a single cut's; without the
        /// kind the two could not be told apart in the same series. A group is
        /// a third thing again — several neurons cut as one proposal — and the
        /// benchmark for the experiment counts exactly these records.
        kind: String,
        /// Hidden neurons the accepted winner was asked to cut.
        cuts: usize,
        /// Hidden neurons the dry-run predicted, requested plus cascade.
        estimated_hidden: usize,
        /// Synapses the dry-run predicted.
        estimated_synapses: usize,
        /// Growth units the dry-run predicted.
        estimated_growth_units: f64,
        /// Hidden neurons the accepted creature actually removed.
        ///
        /// Signed: an accepted transform may add structure on one axis while
        /// the growth units it is judged on still fall, and clamping that to
        /// zero would report the addition as "removed nothing".
        actual_hidden: i64,
        /// Synapses the accepted creature actually removed; signed, as above.
        actual_synapses: i64,
        /// Growth units the accepted creature actually removed.
        actual_growth_units: f64,
    },
    /// Cohort sizing against the wall clock (Issue #58).
    ///
    /// Written after every full cohort so `--report` can show whether runs are
    /// budget-starved: a persistent trim says the budget, not the algorithm, is
    /// the binding constraint.
    Budget {
        /// Rolling full-corpus cost estimate, milliseconds per creature.
        #[serde(default)]
        est_ms_per_creature: f64,
        /// Wall clock left when the cohort was sized.
        #[serde(default)]
        remaining_secs: u64,
        /// Entries scored, excluding the incumbent baseline.
        #[serde(default)]
        entries: usize,
        /// Individual entries dropped to fit the budget.
        #[serde(default)]
        dropped_individuals: usize,
        /// Bundle entries dropped to fit the budget.
        #[serde(default)]
        dropped_bundles: usize,
    },
    /// What the run tried, kept and rejected (Issue #59).
    Winners {
        /// Sampled winners promoted to full scoring.
        #[serde(default)]
        screened: usize,
        /// Distinct UUIDs with a full-corpus positive of their own.
        #[serde(default)]
        confirmed: usize,
        /// Hidden neurons removed by accepted winners.
        #[serde(default)]
        applied: usize,
        /// Confirmed winners still standing at the end of the run.
        #[serde(default)]
        carried: usize,
        /// Bundle plans scored.
        #[serde(default)]
        plans: usize,
        /// Plans skipped because a cut no longer proposed.
        #[serde(default)]
        skipped: usize,
        /// Cuts in the largest accepted winner.
        #[serde(default)]
        best_cuts: usize,
        /// Full-corpus delta of that winner.
        #[serde(default)]
        best_delta: f64,
        /// Cohort entries dropped over budget.
        #[serde(default)]
        dropped: usize,
        /// Rolling cost estimate, milliseconds per creature.
        #[serde(default)]
        est_ms_per_creature: u64,
    },
    /// Loop stopped.
    Stop {
        /// Why the loop ended.
        reason: String,
        /// Authoritative local accepts.
        accepts: u64,
        /// Batches attempted.
        experiments: u64,
        /// Final authoritative score.
        final_score: f64,
        /// Cumulative score gain from the opening parent.
        cumulative_delta: f64,
        /// Distinct hidden UUIDs this run moved from unscreened to screened
        /// (Issue #77).
        ///
        /// Zero while unchecked neurons remain is the plateau signature: the
        /// run reported well-formed coverage without advancing it.
        #[serde(default)]
        newly_screened: usize,
        /// Hidden neurons left on the final incumbent.
        #[serde(default)]
        final_hidden: usize,
        /// Synapses left on the final incumbent.
        #[serde(default)]
        final_synapses: usize,
        /// Wall-clock milliseconds spent in the optimisation loop.
        #[serde(default)]
        elapsed_ms: u64,
    },
}

/// Append `event` as one JSON line.
pub fn append(path: &Path, event: &Event) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let mut line = serde_json::to_string(event).map_err(|e| e.to_string())?;
    line.push('\n');
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(line.as_bytes())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

/// Unix seconds for journal timestamps (attached by callers when useful).
pub fn unix() -> u64 {
    now_unix()
}
