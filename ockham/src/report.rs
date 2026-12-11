//! Summarise `experiments.jsonl` journals (Issue #10, extended by #11).
//!
//! Distinguishes **local cumulative Ockham improvement** from **population
//! headroom** when re-entry records exist. Tiny accepted steps are kept in the
//! cumulative trajectory rather than dismissed.
//!
//! Issue #11 adds the measures needed to compare one named ordering against
//! the random control on equal terms: time to the first authoritative local
//! winner, candidates screened before it, accepted-win size distribution,
//! scorer calls consumed and growth-cost reduction. Cumulative gain — not the
//! single largest cut — remains the headline.

use std::path::Path;

use serde::Serialize;

use crate::ablation::growth_units;
use crate::blocked::{BlockedBreakdown, BlockedReason};
use crate::coverage::{Coverage, Passes, Winners};
use crate::journal::Event;
use crate::ordering::Ordering;

/// Aggregate view of one or more journals.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Report {
    /// Journals consumed.
    pub journals: Vec<String>,
    /// Named ordering from the first start record.
    pub ordering: Option<Ordering>,
    /// Random exploration quota from the first start record.
    pub ordering_random_quota: Option<f64>,
    /// Opening authoritative score (first start record).
    pub opening_score: Option<f64>,
    /// Final authoritative score (last stop record).
    pub final_score: Option<f64>,
    /// `final - opening`.
    pub cumulative_delta: Option<f64>,
    /// Authoritative local accepts.
    pub accepts: u64,
    /// Sweep batches.
    pub experiments: u64,
    /// Full-cohort accepts (from `full` records).
    pub full_accepts: u64,
    /// Full-cohort rejects.
    pub full_rejects: u64,
    /// Sampled screen scorer calls consumed.
    pub screen_calls: u64,
    /// Full-corpus scorer cohort calls consumed.
    pub full_calls: u64,
    /// Progressive screening stage calls consumed (Issue #104).
    ///
    /// `0` on a fixed-rate control run, which journals no stage records: the
    /// figure says how much laddering happened, not how much screening did.
    pub screen_stage_calls: u64,
    /// Records the screening ladder read across those stages (Issue #104).
    ///
    /// The economics the ladder is judged on — scorer records per candidate —
    /// are this divided by the candidates screened.
    pub screen_stage_records: u64,
    /// Candidates a ladder stage rejected before the promotion stage (#104).
    pub screen_stage_rejected: u64,
    /// Screen-coverage records filed across the run (Issue #36).
    ///
    /// Since #93 this counts every neuron the sweep **visited** and filed a
    /// record for, not only the candidates the scorer screened — so a series
    /// spanning that release steps up where the definition widened.
    pub screened: u64,
    /// Sweeps rebuilt after visiting every hidden neuron (Issue #77).
    ///
    /// A restart says a run screened the creature end to end and rolled into
    /// re-screening the stalest neurons — the opposite of the idle spin it
    /// replaced.
    pub sweep_restarts: u64,
    /// Screening batches run after a replay accept ended the search (#91).
    ///
    /// The runs that carry these are the `replay-accepts` runs:
    /// without the figure, a run that screened four hundred neurons after its
    /// cut is indistinguishable in the report from one that screened none.
    pub coverage_tail_batches: u64,
    /// Hidden neurons on the incumbent at the last coverage record (Issue #37).
    pub hidden: Option<usize>,
    /// Hidden neurons carrying tags, at that same record (Issue #40).
    pub tagged: Option<usize>,
    /// The coverage denominator — every hidden neuron and every synapse.
    ///
    /// Derived from `hidden` + `synapses`, so a journal written before #74 is
    /// reported on the new denominator rather than replaying the old
    /// overstatement, and one written before #137 carries no synapse visits and
    /// reports exactly the population it measured.
    pub checkable: Option<usize>,
    /// Visit keys screened at least once, at that same record.
    pub checked: Option<usize>,
    /// Synapse visits on that incumbent, one per ordered pair (Issue #137).
    ///
    /// The edge half of `checkable`. `None` on a journal with no coverage
    /// record; `Some(0)` on one written before #137.
    pub synapses: Option<usize>,
    /// Synapse visits screened at least once, at that same record (#137).
    pub synapses_checked: Option<usize>,
    /// Checked UUIDs the razor could propose no cut for (Issue #93).
    ///
    /// A subset of `checked`: the sweep visited them and the structure — an
    /// aggregate squash downstream, a typed synapse — left nothing to score.
    pub blocked: Option<usize>,
    /// `blocked` split by reason code, at that same record (Issue #103).
    ///
    /// The work list: the counts sum to `blocked`, and the largest of them is
    /// the category a new proposal path would pay for. `None` on a journal with
    /// no coverage record.
    pub blocked_by_reason: Option<BlockedBreakdown>,
    /// The largest blocked category's code, at that same record (Issue #103).
    ///
    /// Derived from `blocked_by_reason` so the report can never disagree with
    /// it; `None` when nothing is blocked.
    pub dominant_blocked_reason: Option<String>,
    /// Blocked reasons per screening epoch, in the order the journals name them
    /// (Issue #103).
    ///
    /// The coverage figures above are the **latest** snapshot, so on their own
    /// they cannot answer "was this category always this large?". Every epoch
    /// the journals carry keeps its freshest breakdown here, which is what makes
    /// historical blocked reasons inspectable across epochs.
    pub blocked_epochs: Vec<EpochBlocked>,
    /// Hidden UUIDs still never screened, at that same record (Issue #40).
    pub unchecked: Option<usize>,
    /// Hidden neurons cut by the run that wrote that record (Issue #40).
    pub cut: Option<usize>,
    /// `checked / checkable * 100` at that same record, for that epoch alone.
    pub coverage_percent: Option<f64>,
    /// Corpus identity the coverage figures were measured against (Issue #102).
    ///
    /// Every coverage figure above is a statement about this corpus and no
    /// other: `coverage_percent: 100.0` means the sweep finished this epoch,
    /// not that Ockham is done. `None` on a journal written before #100, whose
    /// coverage records name no epoch.
    pub corpus_identity: Option<String>,
    /// Complete sweeps over the creature, and the pass in progress (#140).
    ///
    /// Read from the same coverage record as the figures above — the **last**
    /// one read, exactly like the epoch beside it — so `report` and
    /// `coverage.txt` / `coverage.json` can never disagree about how many
    /// passes an epoch has had. `sweep_restarts` counts the same restarts from
    /// the `sweepRestart` records themselves and agrees with
    /// `passes.sweep_restarts_run` for a single run's journal; over several
    /// journals it is a total across runs while this stays the last snapshot.
    /// `None` on a journal with no coverage record, and on one written before
    /// #140.
    pub passes: Option<Passes>,
    /// Screening throughput, its funnel and the rescan ETAs (Issue #162).
    ///
    /// Read from the same coverage record as the figures above, so `report`,
    /// `coverage.json` and `coverage.txt` quote the same rates. Replaced by
    /// each later snapshot exactly as the pass counters beside it are, absence
    /// included: a run that measured no throughput reported none, and holding
    /// an older run's rate beside newer coverage figures is the disagreement
    /// this field exists to prevent. `None` on a journal with no coverage
    /// record, and on one written before #162.
    pub throughput: Option<crate::throughput::Throughput>,
    /// Whether the sweep had reached every hidden neuron of that epoch.
    ///
    /// Derived from the same record as the percentage, so `report` can never
    /// disagree with `coverage.txt` about what a finished sweep is. `None` when
    /// the journal carries no coverage record.
    pub sweep_complete: Option<bool>,
    /// What the run tried, kept and rejected (Issue #59); `None` on older
    /// journals, which carry no winners record.
    pub winners: Option<Winners>,
    /// Rolling full-corpus cost estimate from the last budget record (Issue #58).
    pub est_ms_per_creature: Option<f64>,
    /// Cohort entries dropped over budget across the journals.
    pub budget_dropped: usize,
    /// Full cohorts that had to be trimmed to fit the wall clock.
    pub budget_trims: u64,
    /// Milliseconds from the loop start to the first authoritative local win.
    pub first_win_ms: Option<u64>,
    /// Candidates screened before the first authoritative local win.
    pub candidates_before_first_win: Option<u64>,
    /// **Visits** cut by each accepted winner, in acceptance order.
    ///
    /// A visit, not a neuron, since Issue #138: an accepted edge cut names one
    /// synapse visit key and removes no hidden neuron of its own, and counting
    /// it as a neuron would credit the razor with structure it never took.
    /// `synapse_hidden_removed` below is what says how many neurons an edge cut
    /// actually stranded.
    pub accepted_cut_sizes: Vec<usize>,
    /// Total visits cut across every accepted winner.
    pub accepted_cuts: usize,
    /// Wall-clock milliseconds spent in the optimisation loop.
    pub elapsed_ms: Option<u64>,
    /// Authoritative local accepts per hour of loop wall-clock.
    pub accepts_per_hour: Option<f64>,
    /// Opening `hidden + synapses / 10` growth units.
    pub opening_growth_units: Option<f64>,
    /// Final `hidden + synapses / 10` growth units.
    pub final_growth_units: Option<f64>,
    /// `opening - final` growth units; positive means structure was removed.
    pub growth_units_saved: Option<f64>,
    /// Visits cut per hour of loop wall-clock (#106), as `accepted_cuts` counts
    /// them — a hidden neuron, a group's neuron, or an edge (#138).
    pub cuts_per_hour: Option<f64>,
    /// Growth units removed per hour of loop wall-clock (Issue #106).
    pub growth_units_saved_per_hour: Option<f64>,
    /// Hidden neurons the exact cleanup pre-pass removed before screening (#110).
    ///
    /// Structure proven redundant costs no scorer budget to remove, so it is
    /// counted apart from the accepts: a run that opened by canonicalising its
    /// incumbent shed this much before the first statistical screen.
    pub exact_cleanup_hidden_removed: usize,
    /// Synapses the pre-pass removed; signed, as an IDENTITY collapse can add
    /// synapses while its growth units still fall (#110).
    pub exact_cleanup_synapses_removed: i64,
    /// Growth units the pre-pass saved (#110).
    pub exact_cleanup_growth_units_saved: f64,
    /// Wall-clock the pre-pass cost, in milliseconds (#110).
    pub exact_cleanup_ms: u64,
    /// Accepted winners carrying an estimated-versus-actual record (#106).
    ///
    /// Beside the two totals so a missing ratio is never ambiguous: `0` says no
    /// accept was recorded, and a non-zero count with no ratio says the
    /// accepted cuts were predicted to save nothing.
    pub cascade_accepts: u64,
    /// Growth units the cascade dry-run predicted across accepted cuts (#106).
    pub cascade_estimated_growth_units: Option<f64>,
    /// Growth units those accepted cuts actually removed (Issue #106).
    pub cascade_actual_growth_units: Option<f64>,
    /// `actual / estimated` across accepted cuts; `1.0` is a perfect estimate.
    ///
    /// Below `1.0` the dry-run over-promised — an accepted winner kept
    /// structure the topology said would go, which a constant substitution or a
    /// bundle legitimately does. Above `1.0` it under-promised.
    pub cascade_estimate_ratio: Option<f64>,
    /// Group candidates the full corpus accepted (Issue #108).
    ///
    /// The experiment's own economics: how often a bounded neighbourhood beat
    /// the incumbent, what it took with it, and what that was worth per hour of
    /// wall clock. Zero on a run without `--group-cuts`, which is what a
    /// control run must report.
    pub group_accepts: u64,
    /// Hidden neurons those accepted groups were asked to cut.
    pub group_cuts_accepted: usize,
    /// Hidden neurons those accepted groups actually removed, cascade included.
    pub group_hidden_removed: i64,
    /// Synapses those accepted groups actually removed.
    pub group_synapses_removed: i64,
    /// Growth units those accepted groups actually removed.
    pub group_growth_units_removed: f64,
    /// Hidden neurons removed per accepted group — cascade included.
    pub group_hidden_per_accept: Option<f64>,
    /// Synapses removed per accepted group.
    pub group_synapses_per_accept: Option<f64>,
    /// Growth units removed per accepted group — the size of the average win.
    pub group_growth_units_per_accept: Option<f64>,
    /// Accepted group cuts per wall-clock hour (Issue #108).
    pub group_accepts_per_hour: Option<f64>,
    /// Growth units accepted groups removed per wall-clock hour (Issue #108).
    pub group_growth_units_removed_per_hour: Option<f64>,
    /// Single-synapse candidates the full corpus accepted (Issue #138).
    ///
    /// The finest cut the razor makes, counted apart from the neuron accepts:
    /// a lone edge is 0.1 growth units, so a run whose accepts are all edges
    /// reports a saving that would otherwise look like rounding. Zero on a run
    /// that accepted no edge cut.
    pub synapse_accepts: u64,
    /// Visits those accepted synapse cuts were asked to remove.
    pub synapse_cuts_accepted: usize,
    /// Synapses those accepted synapse cuts actually removed, cascade included.
    ///
    /// Signed, like every other actual figure: a cut whose cleanup rewires
    /// structure may add an edge while its growth units still fall.
    pub synapse_synapses_removed: i64,
    /// Hidden neurons those accepted synapse cuts actually removed.
    ///
    /// `0` for a **pure** edge cut, which is the point of reporting it: a
    /// non-zero figure says the cut stranded neurons the cleanup then took.
    pub synapse_hidden_removed: i64,
    /// Growth units those accepted synapse cuts actually removed.
    pub synapse_growth_units_removed: f64,
    /// Last stop reason.
    pub stop_reason: Option<String>,
    /// Effective seed from the first start record.
    pub seed: Option<u64>,
}

/// One screening epoch's blocked population (Issue #103).
///
/// The freshest coverage snapshot the journals carry for that corpus identity:
/// a run reports the epoch in hand, and the series of these reports how the
/// blocked categories moved as the corpus was extended.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EpochBlocked {
    /// Corpus identity the figures were measured against; `None` pre-#100.
    pub corpus_identity: Option<String>,
    /// Blocked UUIDs in that epoch.
    pub blocked: usize,
    /// That total split by reason code.
    pub blocked_by_reason: BlockedBreakdown,
    /// The same split rendered with each category's share of the total.
    ///
    /// `other 380 (92.2%) · missing-activation 32 (7.8%)`, commonest
    /// first; empty when the epoch blocked nothing. Counts *and* percentages
    /// per epoch is what the issue asks a reader for, and rendering it here
    /// keeps every surface agreeing on one calculation.
    pub reasons: String,
}

/// Read JSONL journals and fold them into a [`Report`].
pub fn summarise(paths: &[impl AsRef<Path>]) -> Result<Report, String> {
    let mut report = Report {
        journals: Vec::new(),
        ordering: None,
        ordering_random_quota: None,
        opening_score: None,
        final_score: None,
        cumulative_delta: None,
        accepts: 0,
        experiments: 0,
        full_accepts: 0,
        full_rejects: 0,
        screen_calls: 0,
        full_calls: 0,
        screen_stage_calls: 0,
        screen_stage_records: 0,
        screen_stage_rejected: 0,
        screened: 0,
        sweep_restarts: 0,
        coverage_tail_batches: 0,
        hidden: None,
        tagged: None,
        checkable: None,
        checked: None,
        synapses: None,
        synapses_checked: None,
        blocked: None,
        blocked_by_reason: None,
        dominant_blocked_reason: None,
        blocked_epochs: Vec::new(),
        unchecked: None,
        cut: None,
        coverage_percent: None,
        corpus_identity: None,
        sweep_complete: None,
        passes: None,
        throughput: None,
        winners: None,
        est_ms_per_creature: None,
        budget_dropped: 0,
        budget_trims: 0,
        first_win_ms: None,
        candidates_before_first_win: None,
        accepted_cut_sizes: Vec::new(),
        accepted_cuts: 0,
        elapsed_ms: None,
        accepts_per_hour: None,
        opening_growth_units: None,
        final_growth_units: None,
        growth_units_saved: None,
        cuts_per_hour: None,
        growth_units_saved_per_hour: None,
        exact_cleanup_hidden_removed: 0,
        exact_cleanup_synapses_removed: 0,
        exact_cleanup_growth_units_saved: 0.0,
        exact_cleanup_ms: 0,
        cascade_accepts: 0,
        cascade_estimated_growth_units: None,
        cascade_actual_growth_units: None,
        cascade_estimate_ratio: None,
        group_accepts: 0,
        group_cuts_accepted: 0,
        group_hidden_removed: 0,
        group_synapses_removed: 0,
        group_growth_units_removed: 0.0,
        group_hidden_per_accept: None,
        group_synapses_per_accept: None,
        group_growth_units_per_accept: None,
        group_accepts_per_hour: None,
        group_growth_units_removed_per_hour: None,
        synapse_accepts: 0,
        synapse_cuts_accepted: 0,
        synapse_synapses_removed: 0,
        synapse_hidden_removed: 0,
        synapse_growth_units_removed: 0.0,
        stop_reason: None,
        seed: None,
    };
    let mut cascade_estimated = 0.0f64;
    let mut cascade_actual = 0.0f64;
    let mut candidates_seen = 0u64;
    for path in paths {
        let path = path.as_ref();
        report.journals.push(path.display().to_string());
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let event: Event = serde_json::from_str(line)
                .map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
            match event {
                Event::Start {
                    seed,
                    ordering,
                    ordering_random_quota,
                    hidden,
                    synapses,
                    opening_score,
                    ..
                } => {
                    if report.seed.is_none() {
                        report.seed = Some(seed);
                        report.ordering = Some(ordering);
                        report.ordering_random_quota = Some(ordering_random_quota);
                    }
                    if report.opening_score.is_none() {
                        report.opening_score = Some(opening_score);
                    }
                    if report.opening_growth_units.is_none() {
                        report.opening_growth_units = Some(growth_units(hidden, synapses));
                    }
                }
                Event::Batch { candidates, .. } => {
                    report.experiments += 1;
                    candidates_seen += candidates as u64;
                }
                // A scan event is not an experiment: it covers every eligible
                // visit in one pass and its economics ride in the throughput
                // lines, not the experiment count.
                Event::Scan { .. } => {}
                Event::SweepRestart { .. } => report.sweep_restarts += 1,
                Event::Cascade {
                    kind,
                    cuts,
                    estimated_growth_units,
                    actual_growth_units,
                    actual_hidden,
                    actual_synapses,
                    ..
                } => {
                    cascade_estimated += estimated_growth_units;
                    cascade_actual += actual_growth_units;
                    report.cascade_accepts += 1;
                    // One accept record per winner, so the group economics are
                    // read off the same series the estimate audit uses rather
                    // than counted twice from a second event (Issue #108).
                    if kind == "group" {
                        report.group_accepts += 1;
                        report.group_cuts_accepted += cuts;
                        report.group_hidden_removed += actual_hidden;
                        report.group_synapses_removed += actual_synapses;
                        report.group_growth_units_removed += actual_growth_units;
                    }
                    // Read off the same series for the same reason (#138): the
                    // accept record is where an edge cut's economics live, and
                    // a second event would let the two figures drift.
                    if kind == "synapse" {
                        report.synapse_accepts += 1;
                        report.synapse_cuts_accepted += cuts;
                        report.synapse_hidden_removed += actual_hidden;
                        report.synapse_synapses_removed += actual_synapses;
                        report.synapse_growth_units_removed += actual_growth_units;
                    }
                }
                Event::CoverageTail { batches, .. } => report.coverage_tail_batches += batches,
                Event::Screen { .. } => report.screen_calls += 1,
                Event::ScreenStage {
                    records_scored,
                    rejected,
                    ..
                } => {
                    report.screen_stage_calls += 1;
                    report.screen_stage_records += records_scored;
                    report.screen_stage_rejected += rejected as u64;
                }
                Event::Screened { screened, .. } => report.screened += screened as u64,
                Event::Coverage {
                    hidden,
                    tagged,
                    checked,
                    synapses,
                    synapses_checked,
                    blocked,
                    blocked_by_reason,
                    cut,
                    corpus_identity,
                    passes,
                    throughput,
                    ..
                } => {
                    // Coverage is a snapshot of one incumbent, not a total:
                    // the last record read is the current state. The percent
                    // comes from `Coverage` so the report can never disagree
                    // with the tag or the commit description.
                    //
                    // `checkable` is derived from `hidden` + `synapses` rather
                    // than read back (#74, #137): a journal written before #74
                    // carries the old `hidden - tagged` denominator, and
                    // replaying it would report the very overstatement #74
                    // removed. Deriving is exact, not a guess — the population
                    // is exactly those two counts, and a pre-#137 record
                    // carries no synapse visits because none were counted.
                    let cov = Coverage {
                        hidden,
                        tagged,
                        checkable: hidden + synapses,
                        checked,
                        synapses,
                        synapses_checked,
                        blocked,
                        // A journal written before #103 carries the total and
                        // no reasons, so the difference is filed as
                        // `unrecorded` rather than left as a breakdown that
                        // silently fails to account for the neurons beside it.
                        blocked_by_reason: account_for_every_blocked(blocked, blocked_by_reason),
                        cut,
                    };
                    report.hidden = Some(cov.hidden);
                    report.tagged = Some(cov.tagged);
                    report.checkable = Some(cov.checkable);
                    report.checked = Some(cov.checked);
                    report.synapses = Some(cov.synapses);
                    report.synapses_checked = Some(cov.synapses_checked);
                    report.blocked = Some(cov.blocked);
                    report.blocked_by_reason = Some(cov.blocked_by_reason);
                    report.dominant_blocked_reason = cov
                        .blocked_by_reason
                        .dominant()
                        .map(|(reason, _)| reason.code().to_string());
                    // One entry per epoch, holding its freshest snapshot: a
                    // later run under the same corpus replaces the figures
                    // rather than appending a second row for the same epoch.
                    record_epoch_blocked(&mut report.blocked_epochs, &corpus_identity, &cov);
                    report.unchecked = Some(cov.unchecked());
                    report.cut = Some(cov.cut);
                    report.coverage_percent = Some(cov.percent());
                    // The epoch belongs to the snapshot, so it moves with it
                    // (#102): a later record from a fresh corpus replaces both
                    // the figures and the identity they were measured against.
                    report.corpus_identity = corpus_identity;
                    report.sweep_complete = Some(cov.sweep_complete());
                    // The pass counters belong to the same snapshot (#140), so
                    // `report` and `coverage.json` name the same pass for the
                    // same run. Replaced with the snapshot exactly as the epoch
                    // beside them is, absence included: a later record that
                    // carries no counters is a run that reported none, and
                    // holding an older run's pass count beside newer coverage
                    // figures is the disagreement this field exists to prevent.
                    report.passes = passes.map(|p| *p);
                    // The rates belong to the same snapshot (#162) — replaced
                    // with it, absence included, for the same reason.
                    report.throughput = throughput.map(|t| *t);
                }
                Event::Budget {
                    est_ms_per_creature,
                    dropped_individuals,
                    dropped_bundles,
                    ..
                } => {
                    // The estimate is a running state, so the last record read
                    // is the current one; the drops are a total.
                    if est_ms_per_creature > 0.0 {
                        report.est_ms_per_creature = Some(est_ms_per_creature);
                    }
                    let dropped = dropped_individuals + dropped_bundles;
                    report.budget_dropped += dropped;
                    if dropped > 0 {
                        report.budget_trims += 1;
                    }
                }
                Event::Winners {
                    screened,
                    confirmed,
                    applied,
                    carried,
                    plans,
                    skipped,
                    best_cuts,
                    best_delta,
                    dropped,
                    est_ms_per_creature,
                } => {
                    report.winners = Some(Winners {
                        screened,
                        confirmed,
                        applied,
                        carried,
                        plans,
                        skipped,
                        best_cuts,
                        best_delta,
                        dropped,
                        est_ms_per_creature,
                    });
                }
                Event::Full {
                    accepted,
                    cuts,
                    elapsed_ms,
                    ..
                } => {
                    report.full_calls += 1;
                    if accepted {
                        report.full_accepts += 1;
                        report.accepted_cut_sizes.push(cuts);
                        report.accepted_cuts += cuts;
                        if report.first_win_ms.is_none() {
                            report.first_win_ms = Some(elapsed_ms);
                            report.candidates_before_first_win = Some(candidates_seen);
                        }
                    } else {
                        report.full_rejects += 1;
                    }
                }
                Event::ExactCleanup {
                    hidden_before,
                    hidden_after,
                    synapses_before,
                    synapses_after,
                    growth_units_saved,
                    ms,
                    ..
                } => {
                    report.exact_cleanup_hidden_removed +=
                        hidden_before.saturating_sub(hidden_after);
                    report.exact_cleanup_synapses_removed +=
                        synapses_before as i64 - synapses_after as i64;
                    report.exact_cleanup_growth_units_saved += growth_units_saved;
                    report.exact_cleanup_ms += ms;
                }
                Event::Stop {
                    reason,
                    accepts,
                    experiments,
                    final_score,
                    cumulative_delta,
                    final_hidden,
                    final_synapses,
                    elapsed_ms,
                    // Per-run progress (Issue #77) is a property of one run
                    // and this report sums many, so a total would be
                    // meaningless: the same uuid is "newly screened" in at
                    // most one of the journals being folded together, and the
                    // figure belongs beside that run's own coverage block.
                    newly_screened: _,
                } => {
                    report.stop_reason = Some(reason);
                    report.accepts = accepts;
                    if experiments > report.experiments {
                        report.experiments = experiments;
                    }
                    report.final_score = Some(final_score);
                    report.cumulative_delta = Some(cumulative_delta);
                    report.final_growth_units = Some(growth_units(final_hidden, final_synapses));
                    report.elapsed_ms = Some(elapsed_ms);
                }
            }
        }
    }
    if report.cumulative_delta.is_none()
        && let (Some(open), Some(final_score)) = (report.opening_score, report.final_score)
    {
        report.cumulative_delta = Some(final_score - open);
    }
    if let (Some(open), Some(fin)) = (report.opening_growth_units, report.final_growth_units) {
        report.growth_units_saved = Some(open - fin);
    }
    if let Some(ms) = report.elapsed_ms.filter(|ms| *ms > 0) {
        let per_hour = 3_600_000.0 / ms as f64;
        report.accepts_per_hour = Some(report.accepts as f64 * per_hour);
        // The two economics an ordering is judged on (Issue #106): confirmed
        // cuts bought per hour, and how much structure they took with them.
        report.cuts_per_hour = Some(report.accepted_cuts as f64 * per_hour);
        report.growth_units_saved_per_hour = report.growth_units_saved.map(|g| g * per_hour);
        // Only when a group was actually accepted: a control run reporting
        // `0.0 per hour` reads as a measured rate, and it measured nothing.
        if report.group_accepts > 0 {
            report.group_accepts_per_hour = Some(report.group_accepts as f64 * per_hour);
            report.group_growth_units_removed_per_hour =
                Some(report.group_growth_units_removed * per_hour);
        }
    }
    if report.group_accepts > 0 {
        let accepts = report.group_accepts as f64;
        report.group_hidden_per_accept = Some(report.group_hidden_removed as f64 / accepts);
        report.group_synapses_per_accept = Some(report.group_synapses_removed as f64 / accepts);
        report.group_growth_units_per_accept = Some(report.group_growth_units_removed / accepts);
    }
    if report.cascade_accepts > 0 {
        report.cascade_estimated_growth_units = Some(cascade_estimated);
        report.cascade_actual_growth_units = Some(cascade_actual);
        if cascade_estimated > 0.0 {
            report.cascade_estimate_ratio = Some(cascade_actual / cascade_estimated);
        }
    }
    Ok(report)
}

/// Make the breakdown account for every blocked uuid in the record.
///
/// The invariant every surface states is that the reason counts sum to
/// `blocked`. A pre-#103 journal carries the total with no reasons at all, and
/// a mixed-version fleet can file a total whose reasons this binary read short;
/// the shortfall is [`BlockedReason::Unrecorded`], which is exactly what that
/// category exists to say. A breakdown that already exceeds the total is left
/// alone — inventing a smaller number would hide the disagreement.
fn account_for_every_blocked(blocked: usize, mut reasons: BlockedBreakdown) -> BlockedBreakdown {
    for _ in 0..blocked.saturating_sub(reasons.total()) {
        reasons.add(BlockedReason::Unrecorded);
    }
    reasons
}

/// Fold one coverage snapshot into the per-epoch blocked history.
///
/// Keyed on the corpus identity and ordered by first appearance, so the series
/// reads oldest epoch first however many journals were folded together.
fn record_epoch_blocked(
    epochs: &mut Vec<EpochBlocked>,
    corpus_identity: &Option<String>,
    cov: &Coverage,
) {
    let entry = EpochBlocked {
        corpus_identity: corpus_identity.clone(),
        blocked: cov.blocked,
        blocked_by_reason: cov.blocked_by_reason,
        reasons: cov.blocked_by_reason.summary().unwrap_or_default(),
    };
    match epochs
        .iter_mut()
        .find(|e| e.corpus_identity == *corpus_identity)
    {
        Some(held) => *held = entry,
        None => epochs.push(entry),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::journal::{self, Event};

    fn start(ordering: Ordering) -> Event {
        Event::Start {
            seed: 7,
            ordering,
            ordering_random_quota: 0.25,
            permutation_identity: "x".into(),
            unchecked_first: false,
            old_corpus_first: 0,
            synapse_visits_deferred: 0,
            hidden: 3,
            synapses: 10,
            opening_score: 0.50,
        }
    }

    fn full(accepted: bool, score: f64, cuts: usize, elapsed_ms: u64) -> Event {
        Event::Full {
            individuals: 1,
            bundles: 0,
            groups: 0,
            accepted,
            score: accepted.then_some(score),
            delta: accepted.then_some(0.000002),
            cuts,
            elapsed_ms,
        }
    }

    #[test]
    fn the_exact_cleanup_record_is_counted_apart_from_the_accepts() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(
            &path,
            &Event::ExactCleanup {
                hidden_before: 12,
                hidden_after: 7,
                synapses_before: 40,
                synapses_after: 22,
                growth_units_saved: 6.8,
                passes: 3,
                rules: vec![
                    ("zero-weight-synapse".into(), 4),
                    ("identity-collapse".into(), 5),
                ],
                ms: 120,
            },
        )
        .unwrap();
        journal::append(&path, &start(Ordering::Random)).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.exact_cleanup_hidden_removed, 5);
        assert_eq!(report.exact_cleanup_synapses_removed, 18);
        assert!((report.exact_cleanup_growth_units_saved - 6.8).abs() <= 1e-12);
        assert_eq!(report.exact_cleanup_ms, 120);
        // Proven structure is not an accept: it cost no scorer call.
        assert_eq!(report.accepts, 0);
        assert_eq!(report.full_calls, 0);
    }

    #[test]
    fn a_journal_without_a_cleanup_record_reports_no_pre_pass_saving() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.exact_cleanup_hidden_removed, 0);
        assert_eq!(report.exact_cleanup_growth_units_saved, 0.0);
    }

    #[test]
    fn report_compounds_tiny_accepts_rather_than_only_the_final_score() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        journal::append(&path, &full(true, 0.500002, 1, 1_000)).unwrap();
        journal::append(&path, &full(true, 0.500004, 1, 2_000)).unwrap();
        journal::append(
            &path,
            &Event::Stop {
                reason: "timeout".into(),
                accepts: 2,
                experiments: 4,
                final_score: 0.500004,
                cumulative_delta: 0.000004,
                final_hidden: 1,
                final_synapses: 8,
                elapsed_ms: 3_600_000,
                newly_screened: 40,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.accepts, 2);
        assert_eq!(report.full_accepts, 2);
        assert!(report.cumulative_delta.unwrap() > 0.0);
        assert_eq!(report.opening_score, Some(0.50));
        assert_eq!(report.final_score, Some(0.500004));
        assert_eq!(report.seed, Some(7));
    }

    #[test]
    fn report_names_the_ordering_and_its_random_quota() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::LowVariance)).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.ordering, Some(Ordering::LowVariance));
        assert_eq!(report.ordering_random_quota, Some(0.25));
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("\"ordering\":\"low-variance\""), "{json}");
    }

    /// Every strategy has to survive the journal, or two runs of different
    /// orderings are indistinguishable in the report that compares them.
    #[test]
    fn every_ordering_strategy_round_trips_through_the_journal_by_name() {
        let tmp = tempfile::tempdir().unwrap();
        for strategy in Ordering::ALL {
            let path = tmp.path().join(format!("{}.jsonl", strategy.name()));
            journal::append(&path, &start(*strategy)).unwrap();
            let written = std::fs::read_to_string(&path).unwrap();
            assert!(
                written.contains(&format!("\"ordering\":\"{}\"", strategy.name())),
                "{strategy}: {written}"
            );
            let report = summarise(&[&path]).unwrap();
            assert_eq!(report.ordering, Some(*strategy), "{strategy}");
        }
    }

    /// Issue #77: a sweep restart is fleet news — a creature screened end to
    /// end and recycled — so the report counts it rather than dropping it.
    #[test]
    fn report_counts_the_sweeps_a_run_rebuilt() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        assert_eq!(summarise(&[&path]).unwrap().sweep_restarts, 0);
        for restarts in 1..=2u64 {
            journal::append(
                &path,
                &Event::SweepRestart {
                    restarts,
                    hidden: 40,
                    newly_screened: 100,
                },
            )
            .unwrap();
        }
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.sweep_restarts, 2);
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("\"sweepRestarts\":2"), "{json}");
    }

    /// Issue #140: `report` reads the pass counters out of the same coverage
    /// record `coverage.json` is built from, so the two cannot disagree about
    /// how many complete sweeps an epoch has had.
    #[test]
    fn report_carries_the_pass_counters_from_the_coverage_record() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        assert_eq!(
            summarise(&[&path]).unwrap().passes,
            None,
            "no coverage record is not pass 1"
        );

        let passes = Passes::new(2, 9, 640, 600);
        journal::append(
            &path,
            &Event::Coverage {
                hidden: 40,
                tagged: 0,
                checkable: 40,
                checked: 40,
                synapses: 0,
                synapses_checked: 0,
                blocked: 0,
                blocked_by_reason: BlockedBreakdown::default(),
                cut: 1,
                corpus_identity: Some("corp-aaaa1111".into()),
                passes: Some(Box::new(passes)),
                throughput: None,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.passes, Some(passes));
        assert_eq!(report.sweep_complete, Some(true));
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("\"sweepsCompletedEpoch\":9"), "{json}");
        assert!(json.contains("\"currentPass\":10"), "{json}");
    }

    /// The counters move with the snapshot they belong to, absence included: a
    /// pre-#140 run summarised after a #140 one must not leave the older run's
    /// pass count standing beside the newer coverage figures.
    #[test]
    fn a_later_coverage_record_without_counters_clears_the_older_ones() {
        let tmp = tempfile::tempdir().unwrap();
        let with_passes = tmp.path().join("a.jsonl");
        let without = tmp.path().join("b.jsonl");
        let coverage = |passes: Option<Passes>| Event::Coverage {
            hidden: 40,
            tagged: 0,
            checkable: 40,
            checked: 12,
            synapses: 0,
            synapses_checked: 0,
            blocked: 0,
            blocked_by_reason: BlockedBreakdown::default(),
            cut: 0,
            corpus_identity: Some("corp-aaaa1111".into()),
            passes: passes.map(Box::new),
            throughput: None,
        };
        journal::append(&with_passes, &coverage(Some(Passes::new(2, 9, 40, 30)))).unwrap();
        journal::append(&without, &coverage(None)).unwrap();

        assert_eq!(
            summarise(&[&with_passes, &without]).unwrap().passes,
            None,
            "the last snapshot decides, exactly as it does for the epoch"
        );
        assert_eq!(
            summarise(&[&without, &with_passes]).unwrap().passes,
            Some(Passes::new(2, 9, 40, 30))
        );
    }

    /// A journal written before the counters existed reports none rather than
    /// a fabricated first pass — an absent measurement is not a measurement.
    #[test]
    fn a_pre_140_journal_reports_no_pass_counters() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        let pre_140 = r#"{"record":"coverage","hidden":40,"tagged":0,"checkable":40,
            "checked":12,"cut":0}"#
            .replace('\n', "");
        std::fs::write(&path, format!("{pre_140}\n")).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.checked, Some(12), "the old figures still read");
        assert_eq!(report.passes, None);
    }

    #[test]
    fn report_measures_discovery_economics_not_just_the_largest_cut() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::LowMeanAbs)).unwrap();
        for batch in 0..2u64 {
            journal::append(
                &path,
                &Event::Batch {
                    batch,
                    candidates: 40,
                    skipped: 2,
                    remaining: 100,
                },
            )
            .unwrap();
            journal::append(
                &path,
                &Event::Screen {
                    winners: 1,
                    losers: 39,
                    ms: 500,
                },
            )
            .unwrap();
            journal::append(&path, &full(false, 0.0, 0, 1_000 * (batch + 1))).unwrap();
        }
        // The third batch finally lands a tiny two-neuron bundle.
        journal::append(
            &path,
            &Event::Batch {
                batch: 2,
                candidates: 40,
                skipped: 0,
                remaining: 20,
            },
        )
        .unwrap();
        journal::append(
            &path,
            &Event::Screen {
                winners: 2,
                losers: 38,
                ms: 500,
            },
        )
        .unwrap();
        journal::append(&path, &full(true, 0.5001, 2, 9_000)).unwrap();
        journal::append(&path, &full(true, 0.5002, 1, 12_000)).unwrap();
        journal::append(
            &path,
            &Event::Stop {
                reason: "timeout".into(),
                accepts: 2,
                experiments: 3,
                final_score: 0.5002,
                cumulative_delta: 0.0002,
                final_hidden: 0,
                final_synapses: 5,
                elapsed_ms: 1_800_000,
                newly_screened: 120,
            },
        )
        .unwrap();

        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.screen_calls, 3);
        assert_eq!(report.full_calls, 4);
        assert_eq!(report.first_win_ms, Some(9_000));
        // 80 candidates screened across the two fruitless batches, then 40 more
        // in the batch that produced the win.
        assert_eq!(report.candidates_before_first_win, Some(120));
        assert_eq!(report.accepted_cut_sizes, vec![2, 1]);
        assert_eq!(report.accepted_cuts, 3);
        assert_eq!(report.elapsed_ms, Some(1_800_000));
        assert_eq!(report.accepts_per_hour, Some(4.0));
        assert_eq!(report.opening_growth_units, Some(growth_units(3, 10)));
        assert_eq!(report.final_growth_units, Some(growth_units(0, 5)));
        assert_eq!(report.growth_units_saved, Some(3.5));
        // Half an hour of loop: three cuts and 3.5 growth units become six
        // cuts and seven growth units an hour (Issue #106).
        assert_eq!(report.cuts_per_hour, Some(6.0));
        assert_eq!(report.growth_units_saved_per_hour, Some(7.0));
    }

    #[test]
    fn accepted_cuts_report_the_estimated_cascade_beside_the_actual_saving() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::CascadeSaving)).unwrap();
        journal::append(
            &path,
            &Event::Cascade {
                kind: "individual".into(),
                cuts: 1,
                estimated_hidden: 3,
                estimated_synapses: 4,
                estimated_growth_units: 3.4,
                actual_hidden: 3,
                actual_synapses: 4,
                actual_growth_units: 3.4,
            },
        )
        .unwrap();
        journal::append(
            &path,
            &Event::Cascade {
                kind: "individual".into(),
                cuts: 1,
                estimated_hidden: 2,
                estimated_synapses: 6,
                estimated_growth_units: 2.6,
                // A constant substitution kept the edge the topology said would
                // go, so the accept removed less than the dry-run promised.
                actual_hidden: 1,
                actual_synapses: 4,
                actual_growth_units: 1.4,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.cascade_accepts, 2);
        assert_eq!(report.cascade_estimated_growth_units, Some(6.0));
        assert_eq!(report.cascade_actual_growth_units, Some(4.8));
        let ratio = report.cascade_estimate_ratio.expect("two accepted cuts");
        assert!((ratio - 0.8).abs() < 1e-9, "{ratio}");
    }

    /// Stop record with `elapsed_ms` of wall clock, for the per-hour figures.
    fn stop(final_score: f64, cumulative_delta: f64, elapsed_ms: u64) -> Event {
        Event::Stop {
            reason: "timeout".into(),
            accepts: 0,
            experiments: 1,
            final_score,
            cumulative_delta,
            final_hidden: 1,
            final_synapses: 8,
            elapsed_ms,
            newly_screened: 0,
        }
    }

    #[test]
    fn group_accepts_report_their_own_economics_beside_the_rest() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        for (kind, cuts, hidden, synapses, units) in [
            ("group", 2usize, 3i64, 7i64, 3.7f64),
            ("group", 3, 5, 13, 6.3),
            // An individual accept in the same run must not be counted in.
            ("individual", 1, 1, 2, 1.2),
        ] {
            journal::append(
                &path,
                &Event::Cascade {
                    kind: kind.into(),
                    cuts,
                    estimated_hidden: hidden as usize,
                    estimated_synapses: synapses as usize,
                    estimated_growth_units: units,
                    actual_hidden: hidden,
                    actual_synapses: synapses,
                    actual_growth_units: units,
                },
            )
            .unwrap();
        }
        journal::append(&path, &stop(0.51, 0.01, 1_800_000)).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.cascade_accepts, 3, "every accept is still audited");
        assert_eq!(report.group_accepts, 2);
        assert_eq!(report.group_cuts_accepted, 5);
        assert_eq!(report.group_hidden_removed, 8);
        assert_eq!(report.group_synapses_removed, 20);
        assert!((report.group_growth_units_removed - 10.0).abs() < 1e-9);
        assert_eq!(report.group_hidden_per_accept, Some(4.0));
        assert_eq!(report.group_synapses_per_accept, Some(10.0));
        assert_eq!(report.group_growth_units_per_accept, Some(5.0));
        // Half an hour of wall clock: two accepts and ten growth units become
        // four accepts and twenty units an hour.
        assert_eq!(report.group_accepts_per_hour, Some(4.0));
        assert_eq!(report.group_growth_units_removed_per_hour, Some(20.0));
    }

    /// Issue #138: a run whose only accept is a lone edge cut reports it as
    /// one synapse accept worth 0.1 growth units, and `growth_units_saved`
    /// reconciles with the opening and final structure.
    #[test]
    fn a_synapse_only_run_reports_its_accepts_and_reconciles_its_saving() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        journal::append(
            &path,
            &Event::Cascade {
                kind: "synapse".into(),
                cuts: 1,
                estimated_hidden: 0,
                estimated_synapses: 1,
                estimated_growth_units: 0.1,
                actual_hidden: 0,
                actual_synapses: 1,
                actual_growth_units: 0.1,
            },
        )
        .unwrap();
        // The opening structure is 3 hidden and 10 synapses; the run cut one
        // edge and no neuron.
        journal::append(
            &path,
            &Event::Stop {
                reason: "timeout".into(),
                accepts: 1,
                experiments: 1,
                final_score: 0.51,
                cumulative_delta: 0.01,
                final_hidden: 3,
                final_synapses: 9,
                elapsed_ms: 1_800_000,
                newly_screened: 0,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();

        assert_eq!(report.synapse_accepts, 1);
        assert_eq!(report.synapse_cuts_accepted, 1);
        assert_eq!(report.synapse_synapses_removed, 1);
        assert_eq!(
            report.synapse_hidden_removed, 0,
            "a pure edge cut takes no neuron with it"
        );
        assert!((report.synapse_growth_units_removed - 0.1).abs() < 1e-9);
        assert_eq!(report.group_accepts, 0, "an edge cut is not a group");
        assert_eq!(report.cascade_accepts, 1, "the accept is still audited");
        assert_eq!(report.cascade_estimate_ratio, Some(1.0));
        let saved = report.growth_units_saved.expect("both ends are journalled");
        assert!(
            (saved - 0.1).abs() < 1e-9,
            "the saving must reconcile with the opening and final structure: {saved}"
        );
        assert!((saved - report.synapse_growth_units_removed).abs() < 1e-9);
    }

    /// A run that accepted no edge cut reports zeroes, never a synapse accept
    /// borrowed from another kind (Issue #138).
    #[test]
    fn a_run_with_no_synapse_accept_reports_none() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        for kind in ["individual", "group", "bundle"] {
            journal::append(
                &path,
                &Event::Cascade {
                    kind: kind.into(),
                    cuts: 1,
                    estimated_hidden: 1,
                    estimated_synapses: 2,
                    estimated_growth_units: 1.2,
                    actual_hidden: 1,
                    actual_synapses: 2,
                    actual_growth_units: 1.2,
                },
            )
            .unwrap();
        }
        journal::append(&path, &stop(0.51, 0.01, 1_800_000)).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.synapse_accepts, 0);
        assert_eq!(report.synapse_cuts_accepted, 0);
        assert_eq!(report.synapse_synapses_removed, 0);
        assert_eq!(report.synapse_hidden_removed, 0);
        assert_eq!(report.synapse_growth_units_removed, 0.0);
        assert_eq!(report.cascade_accepts, 3);
    }

    #[test]
    fn a_control_run_reports_no_group_economics_rather_than_zeroes() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        journal::append(&path, &stop(0.51, 0.01, 1_800_000)).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.group_accepts, 0);
        assert_eq!(report.group_hidden_removed, 0);
        assert_eq!(report.group_hidden_per_accept, None);
        assert_eq!(report.group_synapses_per_accept, None);
        assert_eq!(report.group_growth_units_per_accept, None);
        assert_eq!(report.group_accepts_per_hour, None, "nothing was measured");
        assert_eq!(report.group_growth_units_removed_per_hour, None);
    }

    #[test]
    fn a_journal_with_no_accepted_cuts_reports_no_cascade_comparison() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.cascade_accepts, 0);
        assert_eq!(report.cascade_estimated_growth_units, None);
        assert_eq!(report.cascade_actual_growth_units, None);
        assert_eq!(report.cascade_estimate_ratio, None);
    }

    /// A cut the transform refuses is predicted to save nothing, so an accept
    /// that came from another path — a collapse, a substitution — carries a
    /// zero estimate. The count still says an accept was recorded; only the
    /// ratio is absent, and the two together say which case this is.
    #[test]
    fn an_accept_predicted_to_save_nothing_is_counted_without_a_ratio() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::CascadeSaving)).unwrap();
        journal::append(
            &path,
            &Event::Cascade {
                kind: "individual".into(),
                cuts: 1,
                estimated_hidden: 0,
                estimated_synapses: 0,
                estimated_growth_units: 0.0,
                actual_hidden: 1,
                actual_synapses: 0,
                actual_growth_units: 1.0,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.cascade_accepts, 1);
        assert_eq!(report.cascade_estimated_growth_units, Some(0.0));
        assert_eq!(report.cascade_actual_growth_units, Some(1.0));
        assert_eq!(report.cascade_estimate_ratio, None);
    }

    #[test]
    fn screen_coverage_records_are_totalled_without_inflating_scorer_calls() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        journal::append(
            &path,
            &Event::Screen {
                winners: 1,
                losers: 3,
                ms: 100,
            },
        )
        .unwrap();
        journal::append(
            &path,
            &Event::Screened {
                batch: 0,
                screened: 4,
            },
        )
        .unwrap();
        journal::append(
            &path,
            &Event::Screened {
                batch: 1,
                screened: 2,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.screened, 6);
        assert_eq!(report.screen_calls, 1, "coverage is not a scorer call");
        assert_eq!(
            report.screen_stage_calls, 0,
            "a fixed-rate control run journals no ladder rungs (#104)"
        );
        assert_eq!(report.screen_stage_records, 0);
        assert_eq!(report.screen_stage_rejected, 0);
    }

    /// Issue #104: ladder economics are summed across rungs and journals, and
    /// a rung is never mistaken for a screen call.
    #[test]
    fn ladder_rungs_total_their_records_without_inflating_screen_calls() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        journal::append(
            &path,
            &Event::Screen {
                winners: 1,
                losers: 9,
                ms: 40,
            },
        )
        .unwrap();
        let rung = |stage: usize, rate: f64, entered: usize, rejected: usize, records: u64| {
            Event::ScreenStage {
                batch: 0,
                stage,
                rate,
                phase: stage as u64,
                entered,
                rejected,
                promoted: entered - rejected,
                records_scored: records,
                mean_delta: -0.02,
                ms: 10,
                outcome: if stage == 2 { "promoted" } else { "carried" }.to_string(),
            }
        };
        journal::append(&path, &rung(0, 0.0025, 10, 7, 27_500)).unwrap();
        journal::append(&path, &rung(1, 0.01, 3, 1, 40_000)).unwrap();
        journal::append(&path, &rung(2, 0.05, 2, 1, 150_000)).unwrap();

        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.screen_stage_calls, 3);
        assert_eq!(report.screen_stage_records, 27_500 + 40_000 + 150_000);
        assert_eq!(report.screen_stage_rejected, 9);
        assert_eq!(
            report.screen_calls, 1,
            "a rung is part of one screen, not another scorer call"
        );
    }

    #[test]
    fn the_last_coverage_record_becomes_the_reported_progress() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        journal::append(
            &path,
            &Event::Coverage {
                blocked_by_reason: Default::default(),
                hidden: 12,
                tagged: 2,
                checkable: 12,
                checked: 2,
                synapses: 0,
                synapses_checked: 0,
                blocked: 0,
                cut: 0,
                corpus_identity: None,
                passes: None,
                throughput: None,
            },
        )
        .unwrap();
        // A later run cut two of them and screened more of what was left.
        journal::append(
            &path,
            &Event::Coverage {
                blocked_by_reason: Default::default(),
                hidden: 10,
                tagged: 2,
                checkable: 10,
                checked: 3,
                synapses: 0,
                synapses_checked: 0,
                blocked: 0,
                cut: 2,
                corpus_identity: None,
                passes: None,
                throughput: None,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.hidden, Some(10));
        assert_eq!(report.checked, Some(3));
        assert_eq!(report.coverage_percent, Some(30.0));
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("\"coveragePercent\":30.0"), "{json}");
    }

    /// Every figure of the commit-description block reaches `report` (#40).
    #[test]
    fn the_report_carries_the_whole_coverage_block_not_just_the_percentage() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        journal::append(
            &path,
            &Event::Coverage {
                blocked_by_reason: Default::default(),
                hidden: 5013,
                tagged: 42,
                checkable: 5013,
                checked: 1204,
                synapses: 0,
                synapses_checked: 0,
                blocked: 0,
                cut: 7,
                corpus_identity: None,
                passes: None,
                throughput: None,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.tagged, Some(42));
        assert_eq!(
            report.checkable,
            Some(5013),
            "tagged stay in the denominator"
        );
        assert_eq!(report.unchecked, Some(3809));
        assert_eq!(report.cut, Some(7));
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("\"unchecked\":3809"), "{json}");
    }

    /// Issue #93: the tag, the commit description and `report` must agree, so
    /// the blocked figure reaches the report too — and a journal written
    /// before it existed reports no blocked neurons rather than failing.
    #[test]
    fn the_report_carries_the_blocked_figure_and_reads_a_pre_93_journal() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        journal::append(
            &path,
            &Event::Coverage {
                blocked_by_reason: Default::default(),
                hidden: 5013,
                tagged: 42,
                checkable: 5013,
                checked: 4200,
                synapses: 0,
                synapses_checked: 0,
                blocked: 3000,
                cut: 7,
                corpus_identity: None,
                passes: None,
                throughput: None,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.blocked, Some(3000));
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("\"blocked\":3000"), "{json}");

        assert_eq!(
            report.blocked_by_reason.map(|b| b.total()),
            Some(3000),
            "a journal that names no reasons still accounts for its blocked \
             total, as `unrecorded` (#103)"
        );

        let older = tmp.path().join("pre-93.jsonl");
        std::fs::write(
            &older,
            format!(
                "{}\n",
                r#"{"record":"coverage","hidden":10,"tagged":0,"checkable":10,"checked":4,"cut":0}"#
            ),
        )
        .unwrap();
        let old = summarise(&[&older]).unwrap();
        assert_eq!(old.checked, Some(4));
        assert_eq!(old.blocked, Some(0), "absent means none, not a failed read");
    }

    /// Issue #103: the breakdown reaches `report` too, and the dominant
    /// category is named — that is the figure the next proposal path is aimed
    /// at, and reading it out of the journal must not need a live run.
    #[test]
    fn the_report_names_the_blocked_breakdown_and_its_dominant_category() {
        use crate::blocked::{BlockedBreakdown, BlockedReason};
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        let mut reasons = BlockedBreakdown::default();
        for _ in 0..380 {
            reasons.add(BlockedReason::ValidationFailed);
        }
        for _ in 0..32 {
            reasons.add(BlockedReason::MissingActivation);
        }
        journal::append(
            &path,
            &Event::Coverage {
                blocked_by_reason: reasons,
                hidden: 5013,
                tagged: 0,
                checkable: 5013,
                checked: 4200,
                synapses: 0,
                synapses_checked: 0,
                blocked: 412,
                cut: 0,
                corpus_identity: Some("corp-aaaa1111".into()),
                passes: None,
                throughput: None,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.blocked, Some(412));
        assert_eq!(
            report.blocked_by_reason.map(|b| b.total()),
            Some(412),
            "the breakdown accounts for every blocked uuid"
        );
        assert_eq!(
            report.dominant_blocked_reason.as_deref(),
            Some("validation-failed")
        );
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("\"validationFailed\":380"), "{json}");
    }

    /// The historical half of Issue #103: one entry per screening epoch, each
    /// holding that epoch's freshest breakdown, so how the blocked categories
    /// moved across corpus changes is readable from the journals alone.
    #[test]
    fn blocked_reasons_are_reported_per_epoch_across_corpus_changes() {
        use crate::blocked::{BlockedBreakdown, BlockedReason};
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        let breakdown = |reason: BlockedReason, n: usize| {
            let mut out = BlockedBreakdown::default();
            for _ in 0..n {
                out.add(reason);
            }
            out
        };
        let coverage =
            |identity: &str, blocked: usize, reasons: BlockedBreakdown| Event::Coverage {
                blocked_by_reason: reasons,
                hidden: 100,
                tagged: 0,
                checkable: 100,
                checked: 90,
                synapses: 0,
                synapses_checked: 0,
                blocked,
                cut: 0,
                corpus_identity: Some(identity.into()),
                passes: None,
                throughput: None,
            };
        // Two runs under the old corpus, then one under the new: the first
        // epoch keeps its freshest figures rather than a second row.
        journal::append(
            &path,
            &coverage(
                "corp-old",
                40,
                breakdown(BlockedReason::ValidationFailed, 40),
            ),
        )
        .unwrap();
        journal::append(
            &path,
            &coverage(
                "corp-old",
                30,
                breakdown(BlockedReason::ValidationFailed, 30),
            ),
        )
        .unwrap();
        journal::append(
            &path,
            &coverage(
                "corp-new",
                5,
                breakdown(BlockedReason::MissingActivation, 5),
            ),
        )
        .unwrap();

        let report = summarise(&[&path]).unwrap();
        assert_eq!(
            report.blocked_epochs.len(),
            2,
            "{:?}",
            report.blocked_epochs
        );
        assert_eq!(
            report.blocked_epochs[0].corpus_identity.as_deref(),
            Some("corp-old")
        );
        assert_eq!(
            report.blocked_epochs[0].blocked, 30,
            "the freshest snapshot"
        );
        assert_eq!(
            report.blocked_epochs[0].blocked_by_reason.validation_failed,
            30
        );
        assert_eq!(
            report.blocked_epochs[1].corpus_identity.as_deref(),
            Some("corp-new")
        );
        assert_eq!(
            report.blocked_epochs[1]
                .blocked_by_reason
                .missing_activation,
            5,
            "the new epoch is its own row, never folded into the old one"
        );
        // The current-epoch figures stay the latest snapshot, as before.
        assert_eq!(report.blocked, Some(5));
        assert_eq!(report.corpus_identity.as_deref(), Some("corp-new"));
    }

    /// Issue #102: `report` names the epoch its coverage figures belong to, and
    /// says whether that sweep finished — so a `100%` read out of a journal is
    /// readable as "100% of that corpus", and a later epoch replaces both.
    #[test]
    fn the_report_names_the_epoch_and_whether_that_sweep_finished() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        journal::append(
            &path,
            &Event::Coverage {
                blocked_by_reason: Default::default(),
                hidden: 4,
                tagged: 0,
                checkable: 4,
                checked: 4,
                synapses: 0,
                synapses_checked: 0,
                blocked: 0,
                cut: 1,
                corpus_identity: Some("corp-aaaa1111".into()),
                passes: None,
                throughput: None,
            },
        )
        .unwrap();
        let finished = summarise(&[&path]).unwrap();
        assert_eq!(finished.coverage_percent, Some(100.0));
        assert_eq!(finished.corpus_identity.as_deref(), Some("corp-aaaa1111"));
        assert_eq!(finished.sweep_complete, Some(true));

        // The corpus is extended: the fresh epoch replaces the figures and the
        // identity together, so no `100%` survives the change.
        journal::append(
            &path,
            &Event::Coverage {
                blocked_by_reason: Default::default(),
                hidden: 4,
                tagged: 0,
                checkable: 4,
                checked: 1,
                synapses: 0,
                synapses_checked: 0,
                blocked: 0,
                cut: 0,
                corpus_identity: Some("corp-bbbb2222".into()),
                passes: None,
                throughput: None,
            },
        )
        .unwrap();
        let fresh = summarise(&[&path]).unwrap();
        assert_eq!(fresh.coverage_percent, Some(25.0));
        assert_eq!(fresh.corpus_identity.as_deref(), Some("corp-bbbb2222"));
        assert_eq!(fresh.sweep_complete, Some(false));

        let json = serde_json::to_string(&fresh).unwrap();
        assert!(
            json.contains("\"corpusIdentity\":\"corp-bbbb2222\""),
            "{json}"
        );
        assert!(json.contains("\"sweepComplete\":false"), "{json}");

        // A journal written before the epoch was recorded names none, rather
        // than claiming one.
        let older = tmp.path().join("pre-100.jsonl");
        std::fs::write(
            &older,
            format!(
                "{}\n",
                r#"{"record":"coverage","hidden":10,"tagged":0,"checkable":10,"checked":10,"cut":0}"#
            ),
        )
        .unwrap();
        let old = summarise(&[&older]).unwrap();
        assert_eq!(old.corpus_identity, None);
        assert_eq!(old.sweep_complete, Some(true));
    }

    #[test]
    fn a_journal_with_no_coverage_record_names_no_epoch() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.corpus_identity, None);
        assert_eq!(
            report.sweep_complete, None,
            "no coverage state is not an unfinished sweep"
        );
    }

    /// A journal written before Issue #74 carries the old `hidden - tagged`
    /// denominator. Replaying it verbatim would report the overstatement #74
    /// removed, so the report derives the denominator from `hidden`.
    #[test]
    fn a_pre_issue_74_journal_is_reported_on_the_full_hidden_denominator() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        std::fs::write(
            &path,
            format!(
                "{}{}\n",
                std::fs::read_to_string(&path).unwrap(),
                r#"{"record":"coverage","hidden":5013,"tagged":42,"checkable":4971,"checked":1204,"cut":7}"#
            ),
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(
            report.checkable,
            Some(5013),
            "the old denominator is not replayed"
        );
        assert_eq!(report.unchecked, Some(3809));
        let percent = report.coverage_percent.expect("coverage percent");
        assert!(
            (percent - 1204.0 / 5013.0 * 100.0).abs() < f64::EPSILON,
            "{percent}"
        );
    }

    #[test]
    fn a_journal_with_no_coverage_record_reports_no_block_figures() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.tagged, None);
        assert_eq!(report.checkable, None);
        assert_eq!(report.unchecked, None, "no coverage state is not zero left");
        assert_eq!(report.cut, None);
    }

    #[test]
    fn a_journal_with_no_coverage_record_reports_no_coverage() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.hidden, None);
        assert_eq!(report.checked, None);
        assert_eq!(report.coverage_percent, None, "no coverage state is not 0%");
    }

    #[test]
    fn a_journal_written_before_issue_36_parses_with_no_screen_coverage() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        std::fs::write(
            &path,
            concat!(
                r#"{"record":"start","seed":3,"permutation_identity":"x","hidden":2,"opening_score":0.5}"#,
                "\n",
                r#"{"record":"batch","batch":0,"candidates":2,"skipped":0,"remaining":0}"#,
                "\n",
                r#"{"record":"screen","winners":1,"losers":1,"ms":50}"#,
                "\n",
                r#"{"record":"full","individuals":1,"bundles":0,"accepted":false}"#,
                "\n",
                r#"{"record":"stop","reason":"timeout","accepts":0,"experiments":1,"final_score":0.5,"cumulative_delta":0.0}"#,
                "\n",
            ),
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.screen_calls, 1);
        assert_eq!(report.screened, 0, "old journals carry no coverage records");
        assert_eq!(report.hidden, None, "coverage is absent, not zero");
        assert_eq!(report.coverage_percent, None);
        assert_eq!(report.stop_reason.as_deref(), Some("timeout"));
    }

    #[test]
    fn the_report_carries_the_winner_figures_and_the_budget_trim() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        journal::append(
            &path,
            &Event::Budget {
                est_ms_per_creature: 18_000.0,
                remaining_secs: 240,
                entries: 13,
                dropped_individuals: 24,
                dropped_bundles: 7,
            },
        )
        .unwrap();
        journal::append(
            &path,
            &Event::Winners {
                screened: 38,
                confirmed: 22,
                applied: 1,
                carried: 21,
                plans: 9,
                skipped: 3,
                best_cuts: 14,
                best_delta: 1.2e-4,
                dropped: 31,
                est_ms_per_creature: 18_000,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        let winners = report.winners.expect("winner figures");
        assert_eq!(winners.confirmed, 22);
        assert_eq!(winners.carried, 21);
        assert_eq!(report.est_ms_per_creature, Some(18_000.0));
        assert_eq!(report.budget_dropped, 31);
        assert_eq!(report.budget_trims, 1);
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("\"confirmed\":22"), "{json}");
        assert!(json.contains("\"budgetTrims\":1"), "{json}");
    }

    #[test]
    fn a_journal_with_no_winners_record_reports_none_rather_than_zeroes() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.winners, None);
        assert_eq!(report.est_ms_per_creature, None);
        assert_eq!(report.budget_trims, 0);
    }

    /// An untrimmed cohort still journals its estimate, and must not be counted
    /// as budget-starved.
    #[test]
    fn a_cohort_that_fitted_the_budget_is_not_counted_as_a_trim() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        journal::append(&path, &start(Ordering::Random)).unwrap();
        journal::append(
            &path,
            &Event::Budget {
                est_ms_per_creature: 900.0,
                remaining_secs: 2400,
                entries: 44,
                dropped_individuals: 0,
                dropped_bundles: 0,
            },
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.budget_trims, 0);
        assert_eq!(report.budget_dropped, 0);
        assert_eq!(report.est_ms_per_creature, Some(900.0));
    }

    #[test]
    fn a_journal_written_before_issue_11_still_parses_as_the_random_control() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("experiments.jsonl");
        std::fs::write(
            &path,
            concat!(
                r#"{"record":"start","seed":3,"permutation_identity":"x","hidden":2,"opening_score":0.5}"#,
                "\n",
                r#"{"record":"full","individuals":1,"bundles":0,"accepted":true,"score":0.6,"delta":0.1}"#,
                "\n",
                r#"{"record":"stop","reason":"timeout","accepts":1,"experiments":1,"final_score":0.6,"cumulative_delta":0.1}"#,
                "\n",
            ),
        )
        .unwrap();
        let report = summarise(&[&path]).unwrap();
        assert_eq!(report.ordering, Some(Ordering::Random));
        assert_eq!(report.accepts, 1);
        assert_eq!(report.first_win_ms, Some(0));
        assert_eq!(report.accepted_cut_sizes, vec![0]);
    }
}
