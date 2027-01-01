//! Run entry: establish the fail-closed incumbent baseline (Issue #2).
//!
//! Pruning is not attempted. A later issue wires the 45-minute loop on top of
//! this gate.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;

use neat_core::CreatureExport;
use neat_core::training_data::TrainingDataConfig;
use serde::Serialize;

use crate::baseline::{AuthoritativeBaseline, establish_baseline};
use crate::cancel::CancelToken;
use crate::clock::{Clock, SystemClock};
use crate::config::OckhamConfig;
use crate::corpus::corpus_info;
use crate::incumbent::{Incumbent, IncumbentMeta};
use crate::journal::{self, Event};
use crate::learnings::{
    HistoricalLearning, LearningsStore, Outcome, ReplayConfig, ScreenOutcomeKind, ScreenTry,
    Screened, Verdict, default_host, file_screens, file_verdicts, historical_replay,
    history_epochs, known_failures, oldest_screened_first, prior_corpus_priority, ranked_confirmed,
    replay_cap, screened_uuids,
};
use crate::promote::{
    BundleMember, FullConfig, FullOutcome, LocalWinner, REPLAY_PROBE_LIMIT, apply_available,
    evaluate_full, replay_plans,
};
use crate::scorer::DirectoryScorer;
use crate::screening::{ProgressiveConfig, screen_progressive};
use crate::signature::{DiscoveryReport, MergeIndex, discover};
use crate::stats::{ActivationStats, ensure_activation_stats};
use crate::sweep::{CandidateKind, SampledWinner, Sweep, SweepCandidate, propose};
use crate::tags::{CreatureMeta, OckhamProgress};
use crate::{crate_version, log};

/// Result of a baseline-only run.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BaselineRun {
    /// Crate version.
    pub crate_version: String,
    /// Isolated workspace directory.
    pub workspace: PathBuf,
    /// Incumbent metadata written beside the byte-for-byte copy.
    ///
    /// Describes the creature **as supplied**. When the exact cleanup pre-pass
    /// canonicalised it, the creature the baseline was scored over is the one
    /// `exactCleanup.after` describes (Issue #110).
    pub incumbent: IncumbentMeta,
    /// Authoritative full-corpus scorer baseline. Larger `score` is better.
    pub baseline: AuthoritativeBaseline,
    /// Hidden-neuron activation statistics for the final incumbent.
    pub activation: ActivationStats,
    /// Effective RNG seed.
    pub seed: u64,
    /// Authoritative local accepts during this run.
    pub accepts: u64,
    /// Sweep batches attempted.
    pub experiments: u64,
    /// Why the loop stopped.
    pub stop_reason: String,
    /// Distinct hidden UUIDs this run screened for the first time (Issue #77).
    pub newly_screened: usize,
    /// Cumulative score gain from the opening parent.
    ///
    /// The opening parent is the canonicalised incumbent when the exact
    /// cleanup pre-pass fired, so this counts what *screening* bought; what the
    /// pre-pass removed is reported by `exactCleanup` (Issue #110).
    pub cumulative_delta: f64,
    /// Exact structural cleanup pre-pass, when it ran (Issue #110).
    ///
    /// `None` only under `--no-exact-cleanup`; a pass that removed nothing
    /// still reports, because "already canonical" is a finding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exact_cleanup: Option<crate::canonical::CleanupReport>,
    /// Population re-entry comparison, when a global champion was supplied.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reentry: Option<crate::reentry::ReentryOutcome>,
    /// Optimisation status.
    pub optimisation: &'static str,
}

/// Load the immutable incumbent, copy it, and score the full-corpus baseline.
///
/// Returns an error (fail closed) on invalid creatures, scorer failure or
/// checksum drift. Never writes to [`OckhamConfig::creature`].
///
/// Runs on the real clock; [`establish_run_with_clock`] is the same run with
/// its time source injected.
pub fn establish_run(
    config: &OckhamConfig,
    scorer: &dyn DirectoryScorer,
) -> Result<BaselineRun, String> {
    establish_run_with_clock(config, scorer, &SystemClock)
}

/// [`establish_run`] with the run's budget clock injected (Issue #214).
///
/// Every duration the run's budget arithmetic reads comes from `clock`: its
/// deadline, and the scorer costs the cohort sizing of Issue #58 and the
/// screening reserve of Issue #77 are estimated from. A test can therefore
/// assert what a run *decides* with a given budget left, instead of racing a
/// wall-clock deadline against real sleeps.
pub fn establish_run_with_clock(
    config: &OckhamConfig,
    scorer: &dyn DirectoryScorer,
    clock: &dyn Clock,
) -> Result<BaselineRun, String> {
    establish_run_with_token(config, scorer, clock, &CancelToken::new())
}

/// [`establish_run_with_clock`] with the cancellation token injected, so a
/// test can cancel the run at a chosen point — mid-scan, say — rather than
/// only before it starts.
fn establish_run_with_token(
    config: &OckhamConfig,
    scorer: &dyn DirectoryScorer,
    clock: &dyn Clock,
    cancel: &CancelToken,
) -> Result<BaselineRun, String> {
    let source = config.creature.clone();
    let source_before = std::fs::read(&source).map_err(|e| format!("{}: {e}", source.display()))?;
    let mut incumbent = Incumbent::load(&source).map_err(|e| e.to_string())?;
    log::info(&format!(
        "incumbent {}  neurons={} synapses={} forwardOnly={}",
        incumbent.short_checksum(),
        incumbent.creature.neurons.len(),
        incumbent.creature.synapses.len(),
        incumbent.creature.forward_only
    ));

    let workspace = config.output_dir.join("workspace");
    let incumbent_meta = incumbent
        .write_workspace(&workspace)
        .map_err(|e| e.to_string())?;

    let cfg = TrainingDataConfig::new(incumbent.creature.input, incumbent.creature.output);
    let corpus = corpus_info(&config.training_data, &cfg)?;
    log::detail(&format!(
        "corpus {}  {} records in {} files",
        corpus.identity, corpus.record_count, corpus.file_count
    ));
    let mut creature_meta = CreatureMeta::from_json(&incumbent.text);
    log::detail(&format!(
        "tags: {} creature tags, {} tagged neurons",
        creature_meta.tags.len(),
        creature_meta.neuron_tags.len()
    ));

    // Exact cleanup before any screening (Issue #110). Core's compaction is
    // algebraically exact, but it re-orders f32 arithmetic, so the result is
    // adopted only if its full score does not regress. The baseline is scored
    // here (the original, plus the candidate when the pass changed something)
    // and reused below rather than established a third time. When the
    // creature has an IF whose condition it can check, the pass also streams the
    // corpus once (stopping early once no IF can still be decided) to prove IF
    // signs, so an IF whose condition keeps one sign on every record loses its
    // untaken branch here, not in the sweep (Issue #302).
    let (exact_cleanup, baseline) = if config.exact_cleanup {
        let (report, baseline) = exact_cleanup_pre_pass(
            config,
            clock,
            &mut incumbent,
            &mut creature_meta,
            &corpus,
            scorer,
            &workspace,
        )?;
        (Some(report), baseline)
    } else {
        log::detail("exact cleanup pre-pass disabled (--no-exact-cleanup)");
        let baseline = establish_baseline(
            clock,
            &incumbent,
            &config.training_data,
            &corpus,
            scorer,
            &config.scorer_args,
            &workspace,
        )?;
        (None, baseline)
    };
    let canonicalised = exact_cleanup.as_ref().is_some_and(|r| r.changed);

    log::ok(&format!(
        "authoritative baseline score={} error={} (larger score is better)",
        baseline.score, baseline.error
    ));

    let sample = config.stats_sample_spec();
    log::info(&format!(
        "computing activation statistics ({})",
        if sample.max_records == 0 {
            "full corpus".to_string()
        } else {
            format!("sampled, up to {} records", sample.max_records)
        }
    ));
    let activation = ensure_activation_stats(
        &incumbent,
        &config.training_data,
        &corpus,
        &workspace,
        crate::stats::DEFAULT_CHUNK_RECORDS,
        &sample,
    )?;
    log::detail(&format!(
        "activation stats: {} hidden neurons, {} inputs, {}/{} records, {}ms{}{}",
        activation.neurons.len(),
        activation.inputs.len(),
        activation.record_count,
        activation.corpus_record_count,
        activation.scan_ms,
        if activation.stopped_early {
            " (converged)"
        } else {
            ""
        },
        if activation.from_cache {
            " (cache)"
        } else {
            ""
        }
    ));

    std::fs::create_dir_all(&config.output_dir)
        .map_err(|e| format!("{}: {e}", config.output_dir.display()))?;
    // Tagged when the pre-pass rewrote the creature: `best.json` must be the
    // creature the baseline was scored over, tags and all.
    let opening_best = if canonicalised {
        creature_meta
            .serialize_with(&incumbent.creature, true)
            .map_err(|e| format!("tag best.json: {e}"))?
    } else {
        incumbent.text.clone()
    };
    std::fs::write(config.output_dir.join("best.json"), &opening_best)
        .map_err(|e| format!("best.json: {e}"))?;

    let loop_out = ockham_loop(
        config,
        clock,
        scorer,
        &corpus,
        incumbent,
        activation,
        baseline.score,
        baseline.scorer_ms,
        creature_meta,
        &baseline,
        &workspace,
        cancel,
    )?;

    let reentry = if let Some(path) = &config.global_champion {
        log::info("re-scoring Ockham best against the supplied global champion");
        let best =
            Incumbent::load(&config.output_dir.join("best.json")).map_err(|e| e.to_string())?;
        let champion = Incumbent::load(path).map_err(|e| e.to_string())?;
        let outcome = crate::reentry::compare_with_champion(
            scorer,
            &config.training_data,
            &best,
            &champion,
            baseline.score,
            config.min_improvement,
            &workspace.join("reentry"),
            &config.output_dir.join("population-candidate.json"),
        )?;
        log::info(&format!(
            "re-entry population_ready={} headroom={:.3e} ockham={} champion={}",
            outcome.population_ready,
            outcome.population_headroom,
            outcome.ockham_score,
            outcome.champion_score
        ));
        Some(outcome)
    } else {
        None
    };

    let source_after = std::fs::read(&source).map_err(|e| format!("{}: {e}", source.display()))?;
    if source_after != source_before {
        return Err(format!(
            "source creature {} was modified; aborting",
            source.display()
        ));
    }

    Ok(BaselineRun {
        crate_version: crate_version().to_string(),
        workspace,
        incumbent: incumbent_meta,
        baseline,
        activation: loop_out.activation,
        seed: loop_out.seed,
        accepts: loop_out.accepts,
        experiments: loop_out.experiments,
        stop_reason: loop_out.stop_reason,
        newly_screened: loop_out.newly_screened,
        cumulative_delta: loop_out.cumulative_delta,
        exact_cleanup,
        reentry,
        optimisation: "complete",
    })
}

/// File name of the cleanup report written beside `best.json` (Issue #110).
pub const EXACT_CLEANUP_FILE: &str = "exact-cleanup.json";

/// Canonicalise the incumbent with core's exact compaction before any screening.
///
/// Runs [`crate::canonical::canonicalise`] to a fixed point, then, when the
/// creature has a checkable IF, streams the corpus once (stopping early once no IF
/// can still be decided) to prove which IF conditions keep one sign on every record and
/// flattens those IFs through core ([`crate::canonical::flatten_corpus_decided`],
/// Issue #302). When it changed something, the original and the compacted creature are each given
/// one full score, and the compacted creature is adopted only if its score is not lower (larger is
/// better; any drop, even one caused by f32 rounding, counts as a regression). Otherwise the
/// original is kept and the report says why. When nothing changed, the original gets its one
/// baseline score as before.
///
/// Returns the report and the baseline of the creature that was kept, so the
/// caller never scores it again. The report is filed to `exact-cleanup.json`
/// after the decision, so it matches what was adopted.
///
/// Provenance is carried, not dropped: per-neuron tags for surviving neurons
/// are kept and tags for removed neurons go with them
/// ([`CreatureMeta::retain_neurons`]), the byte-for-byte workspace copy of the
/// source creature is untouched, and the adopted creature is what `best.json`
/// opens on.
fn exact_cleanup_pre_pass(
    config: &OckhamConfig,
    clock: &dyn Clock,
    incumbent: &mut Incumbent,
    meta: &mut CreatureMeta,
    corpus: &crate::corpus::CorpusInfo,
    scorer: &dyn DirectoryScorer,
    workspace: &std::path::Path,
) -> Result<(crate::canonical::CleanupReport, AuthoritativeBaseline), String> {
    let started = Instant::now();
    let done = crate::canonical::canonicalise(&incumbent.creature).map_err(|e| e.to_string())?;
    // One streaming pass proves which IF conditions keep one sign on every
    // record (Issue #302); core's cleanup flattens the proven ones.
    let decided = crate::corpus_if::decide_corpus_ifs(
        &done.creature,
        &config.training_data,
        corpus,
        crate::stats::DEFAULT_CHUNK_RECORDS,
    )?;
    log::detail(&format!(
        "corpus decides {} IF branch(es) before the prune search",
        decided.len()
    ));
    let done = crate::canonical::flatten_corpus_decided(done, &incumbent.creature, &decided)
        .map_err(|e| e.to_string())?;
    let ms = started.elapsed().as_millis() as u64;
    let mut report = done.report;
    log::info(&format!("{} in {ms}ms", report.summary()));
    for tally in &report.rules {
        log::detail(&format!(
            "exact rule {}: ×{} removing {} neuron(s) and {} synapse(s), {:.1} growth units",
            tally.rule,
            tally.applications,
            tally.neurons_removed,
            tally.synapses_removed,
            tally.growth_units_saved
        ));
    }
    for note in &report.rejected {
        log::warn(&format!("exact cleanup: {note}"));
    }

    // Each call holds one creature, so cohort mode saves nothing here, and the
    // compacted creature may be published on these scores alone: they are the
    // ordinary scorer's (Issue #310, no publication without ordinary
    // verification), which also prices the baseline as two ordinary creatures.
    let ordinary = scorer.without_cohort();
    let scorer: &dyn DirectoryScorer = ordinary.as_deref().unwrap_or(scorer);
    // The recorded args must name the scorer that produced the baseline: in
    // cohort mode the pre-pass scores with the ordinary scorer, so `--cohort`
    // is dropped from the record too (Issue #310, no publication without
    // ordinary verification).
    let baseline_args: Vec<String> = ordinary
        .as_ref()
        .map(|_| {
            config
                .scorer_args
                .iter()
                .filter(|a| a.as_str() != crate::scorer::COHORT_FLAG)
                .cloned()
                .collect()
        })
        .unwrap_or_else(|| config.scorer_args.clone());
    let score = |who: &Incumbent| {
        establish_baseline(
            clock,
            who,
            &config.training_data,
            corpus,
            scorer,
            &baseline_args,
            workspace,
        )
    };
    let original = score(incumbent)?;
    let mut adopted = None;
    // Before the compacted creature is scored for adoption (Issue #328). Core
    // may hand back a rewrite that breaks a frozen mark it does not check (its
    // `simplifyLargeWeights` rescales a frozen neuron's bias), so a breach
    // discards the rewrite and keeps the original, like a lower score does.
    let frozen_breach = report
        .changed
        .then(|| crate::incumbent::guard_frozen(&incumbent.creature, &done.creature).err())
        .flatten();
    if let Some(breach) = frozen_breach {
        let reason =
            format!("compacted creature breaks a frozen mark: {breach}; keeping the original");
        log::warn(&format!("exact cleanup: {reason}"));
        report.retain_original(reason);
    } else if report.changed {
        let candidate = Incumbent::from_creature(done.creature, "ockham-canonical")
            .map_err(|e| e.to_string())?;
        // The compacted score wrote `baseline.json` last (or failed part-way),
        // so a kept original needs its own record restored.
        let restore_original = || -> Result<(), String> {
            let json = serde_json::to_string_pretty(&original).map_err(|e| e.to_string())?;
            std::fs::write(workspace.join("baseline.json"), json)
                .map_err(|e| format!("baseline.json: {e}"))
        };
        match score(&candidate) {
            Err(e) => {
                let reason =
                    format!("scoring the compacted creature failed: {e}; keeping the original");
                log::warn(&format!("exact cleanup: {reason}"));
                report.retain_original(reason);
                restore_original()?;
            }
            Ok(compacted) if compacted.score < original.score => {
                let reason = format!(
                    "compacted creature scored {} below the original {}; keeping the original",
                    compacted.score, original.score
                );
                log::warn(&format!("exact cleanup: {reason}"));
                report.retain_original(reason);
                restore_original()?;
            }
            Ok(compacted) => adopted = Some((candidate, compacted)),
        }
    }

    std::fs::create_dir_all(&config.output_dir)
        .map_err(|e| format!("{}: {e}", config.output_dir.display()))?;
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    std::fs::write(config.output_dir.join(EXACT_CLEANUP_FILE), json)
        .map_err(|e| format!("{EXACT_CLEANUP_FILE}: {e}"))?;
    let Some((candidate, compacted)) = adopted else {
        return Ok((report, original));
    };

    meta.retain_neurons(&candidate.creature);
    *incumbent = candidate;
    journal::append(
        &config.output_dir.join("experiments.jsonl"),
        &Event::ExactCleanup {
            hidden_before: report.before.hidden_neurons,
            hidden_after: report.after.hidden_neurons,
            synapses_before: report.before.synapses,
            synapses_after: report.after.synapses,
            growth_units_saved: report.growth_units_saved,
            passes: report.passes,
            rules: report
                .rules
                .iter()
                .map(|t| (t.rule.clone(), t.applications))
                .collect(),
            ms,
        },
    )?;
    Ok((report, compacted))
}

struct LoopOut {
    activation: ActivationStats,
    seed: u64,
    accepts: u64,
    experiments: u64,
    stop_reason: String,
    newly_screened: usize,
    cumulative_delta: f64,
}

/// Most confirmed winners carried between batches (Issue #56).
///
/// The pool costs nothing to score — its members join bundles only — but it
/// does feed the plan generator, so it is bounded rather than unbounded.
pub const MAX_CONFIRMED_POOL: usize = 64;

/// Weight of the newest cohort in the rolling cost estimate (Issue #58).
const FULL_COST_SMOOTHING: f64 = 0.3;

/// Splits the known wins a replay re-scores into the three ways it judges them.
///
/// A ranked edge (it has a range product, Issue #308) is scored alone, on any
/// strictly higher full score. An unranked bare deletion (Issue #309) is scored
/// as an individual on its own paired full score and never enters a combined
/// plan, where another win could carry it. Every other win may be combined.
fn split_replay_wins(
    applied: &[String],
    range_products: &HashMap<String, f64>,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut ranked = Vec::new();
    let mut bare = Vec::new();
    let mut plain = Vec::new();
    for uuid in applied {
        let bucket = if range_products.contains_key(uuid) {
            &mut ranked
        } else if crate::sweep::is_bare_deletion_key(uuid) {
            &mut bare
        } else {
            &mut plain
        };
        bucket.push(uuid.clone());
    }
    (ranked, bare, plain)
}

/// Safety multiple applied to a cost estimate derived from a screen (Issue #58).
const SCREEN_FALLBACK_SAFETY: f64 = 1.5;

/// Full-corpus multiple assumed when the screen sample rate is unknown.
const SCREEN_FALLBACK_MULTIPLE: f64 = 20.0;

/// Fraction of the remaining budget reserved for applying a win (Issue #58).
///
/// `apply_local_win` re-scans activation statistics and writes `best.json`
/// after the cohort returns; a cohort sized to the whole budget would leave
/// nothing to check the win in with.
const BUDGET_RESERVE_FRACTION: f64 = 0.25;

/// How big a full-corpus cohort the remaining wall clock can pay for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CohortBudget {
    /// Nothing measured yet — launch the cohort untrimmed.
    Unmeasured,
    /// At most this many entries besides the incumbent baseline.
    Entries(usize),
    /// Not even a minimal cohort fits; do not start a call that will overrun.
    TooSmall,
}

/// Rolling estimate of full-corpus scorer cost per creature (Issue #58).
///
/// Seeded from the first full cohort of the run and smoothed afterwards, so a
/// single anomalous cohort cannot permanently distort it. Before any full
/// cohort has run, the observed screen cost stands in: a screen scores the same
/// creatures over `sample_rate` of the corpus, so the full cost is roughly the
/// screen cost divided by that rate, with a safety multiple on top.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct CostModel {
    full_per_creature_ms: Option<f64>,
    screen_per_creature_ms: Option<f64>,
    baseline_per_creature_ms: Option<f64>,
    /// Whether a win is re-scored by the ordinary scorer before it is published
    /// (cohort mode, Issue #310). That call runs after the cohort, so the
    /// cohort's budget must leave room for it.
    confirms: bool,
    /// Smoothed wall time of one such confirmation, once one has run.
    confirm_ms: Option<f64>,
    sample_rate: Option<f64>,
    /// What a whole screening batch costs relative to one pass at
    /// [`Self::sample_rate`] — `1.0` for the fixed-rate control (#104).
    batch_multiple: f64,
}

impl CostModel {
    fn new(sample_rate: Option<f64>, batch_multiple: f64) -> Self {
        Self {
            sample_rate,
            batch_multiple,
            ..Self::default()
        }
    }

    /// Record the opening authoritative baseline: one creature, full corpus.
    ///
    /// Kept apart from [`Self::full_per_creature_ms`] deliberately (Issue #77).
    /// It exists to size the screening reserve *before* any cohort has run,
    /// and cohort sizing keeps its own conservative estimate: a single-creature
    /// call is a weaker sample than a cohort, and folding it into the smoothed
    /// rolling estimate would drag every later cohort's sizing towards it.
    fn observe_baseline(&mut self, baseline_ms: u64) {
        if baseline_ms > 0 {
            self.baseline_per_creature_ms = Some(baseline_ms as f64);
        }
    }

    /// Record one ordinary confirmation of a cohort-mode win (Issue #310).
    fn observe_confirm(&mut self, confirm_ms: u64) {
        let sample = confirm_ms as f64;
        self.confirm_ms = Some(match self.confirm_ms {
            None => sample,
            Some(prev) => prev * (1.0 - FULL_COST_SMOOTHING) + sample * FULL_COST_SMOOTHING,
        });
    }

    /// Milliseconds to hold back for the ordinary confirmation of a win.
    ///
    /// Zero unless the scorer is in cohort mode. The measured figure is used
    /// once a confirmation has run; until then it is priced as two ordinary
    /// full-corpus creatures (the incumbent and the winner), from the opening
    /// baseline when there is one — a cohort's amortised per-creature cost would
    /// understate it, because the confirmation shares nothing.
    fn confirm_reserve_ms(&self) -> f64 {
        if !self.confirms {
            return 0.0;
        }
        self.confirm_ms
            .or_else(|| {
                self.baseline_per_creature_ms
                    .or(self.full_per_creature_ms)
                    .map(|ms| ms * 2.0)
            })
            .unwrap_or(0.0)
    }

    /// Milliseconds one screening batch of `candidates` is expected to cost.
    ///
    /// Measured screen cost first; otherwise a full-corpus estimate scaled by
    /// the sample rate, because a screen scores the same creatures over that
    /// fraction of the corpus. With screening disabled there is no cheap
    /// check — the batch *is* a full cohort — so the rate is 1. `None` while
    /// nothing at all has been measured.
    ///
    /// A progressive ladder runs several rungs per batch, so the estimate is
    /// scaled by [`Self::batch_multiple`]; without it a ladder batch is priced
    /// as though only the promotion stage ran, and the screening reserve of #77
    /// is sized against the wrong number (#104). Both figures the model keeps
    /// are per creature *at the promotion rate*, so the multiple applies either
    /// way. It prices the worst case — nothing rejected early — because a
    /// reserve that only covers the lucky batch is not a reserve.
    fn screen_batch_ms(&self, candidates: usize) -> Option<f64> {
        // The incumbent baseline is scored alongside every batch.
        let creatures = candidates as f64 + 1.0;
        if let Some(per_creature) = self.screen_per_creature_ms {
            return Some(per_creature * creatures * self.batch_multiple);
        }
        let full = self
            .full_per_creature_ms
            .or(self.baseline_per_creature_ms)?;
        let rate = match self.sample_rate {
            Some(rate) if rate > 0.0 => rate,
            _ => 1.0,
        };
        Some(full * rate * creatures * self.batch_multiple)
    }

    /// Record one sampled screen: `creatures` includes the incumbent.
    fn observe_screen(&mut self, screen_ms: u64, creatures: usize) {
        if creatures == 0 {
            return;
        }
        self.screen_per_creature_ms = Some(screen_ms as f64 / creatures as f64);
    }

    /// Record one full cohort: `entries` excludes the incumbent baseline.
    fn observe_full(&mut self, full_ms: u64, entries: usize) {
        let sample = full_ms as f64 / (entries + 1) as f64;
        self.full_per_creature_ms = Some(match self.full_per_creature_ms {
            None => sample,
            Some(prev) => prev * (1.0 - FULL_COST_SMOOTHING) + sample * FULL_COST_SMOOTHING,
        });
    }

    /// Best available milliseconds-per-creature estimate.
    fn per_creature_ms(&self) -> Option<f64> {
        if let Some(ms) = self.full_per_creature_ms {
            return Some(ms);
        }
        let screen = self.screen_per_creature_ms?;
        let multiple = match self.sample_rate {
            Some(rate) if rate > 0.0 => 1.0 / rate,
            _ => SCREEN_FALLBACK_MULTIPLE,
        };
        Some(screen * multiple * SCREEN_FALLBACK_SAFETY)
    }

    /// Entries the remaining wall clock can pay for, keeping a check-in reserve.
    fn cohort_budget(&self, remaining: std::time::Duration) -> CohortBudget {
        let Some(per_creature) = self.per_creature_ms().filter(|ms| *ms > 0.0) else {
            return CohortBudget::Unmeasured;
        };
        // The ordinary confirmation of a cohort-mode win runs after the cohort,
        // so the cohort may not claim its time (Issue #310). A budget that
        // cannot pay for both starts no cohort and leaves the win for the next
        // run, exactly as a cohort that cannot finish does.
        let usable = remaining.as_millis() as f64 * (1.0 - BUDGET_RESERVE_FRACTION)
            - self.confirm_reserve_ms();
        // The incumbent baseline is scored in every cohort and buys no cut.
        let creatures = (usable / per_creature).floor();
        if !creatures.is_finite() || creatures < 2.0 {
            return CohortBudget::TooSmall;
        }
        CohortBudget::Entries(creatures as usize - 1)
    }
}

/// Most of the run budget one screening batch may claim as its reserve (#77).
///
/// A batch that cannot fit in half the budget is not a reserve, it is the whole
/// plan; above this share the run keeps its pre-#77 behaviour rather than
/// standing the replay stage down for every pass.
const MAX_SCREEN_RESERVE_SHARE: f64 = 0.5;

/// Whether the wall clock left is down to this run's last screening batch.
///
/// The reserve of Issue #77, and its whole judgement call. The run's job is to
/// advance coverage, so once the budget has fallen to the cost of one screening
/// batch the replay stage stands down and the sweep takes what is left — inside
/// the budget, never past the deadline.
///
/// It is sized at exactly one batch, and it is claimed only when a run has
/// screened **nothing** so far. That is deliberately the smallest reserve that
/// can exist, because the cost falls on full-corpus scoring, which is where
/// accepts actually come from: reserve too much and the fleet screens
/// diligently while pruning nothing — rising coverage that reads as success for
/// weeks. Nothing is held back while the budget is healthy, and nothing is held
/// back at all once the run has advanced coverage once.
fn reserve_stands(
    cost: &CostModel,
    config: &OckhamConfig,
    remaining: std::time::Duration,
    screened_batches: u64,
) -> bool {
    if screened_batches > 0 {
        // This run has already advanced coverage; there is nothing left to
        // guarantee, and replay keeps every millisecond that remains.
        return false;
    }
    let Some(batch_ms) = cost.screen_batch_ms(config.candidates) else {
        // Nothing measured: guessing a reserve would cost replay a cohort for
        // a number we do not have.
        return false;
    };
    let cap = config.timeout.as_millis() as f64 * MAX_SCREEN_RESERVE_SHARE;
    batch_ms <= cap && remaining.as_millis() as f64 <= batch_ms
}

/// What a run tried, kept and rejected — the winners block of the commit
/// description (Issue #59).
#[derive(Debug, Clone, Default)]
struct WinnerTally {
    screened: usize,
    confirmed: HashSet<String>,
    applied: usize,
    plans: usize,
    skipped: usize,
    dropped: usize,
    best_cuts: usize,
    best_delta: f64,
}

impl WinnerTally {
    /// Fold one full-score cohort into the tally.
    fn observe(&mut self, full: &FullOutcome, min_improvement: f64) {
        self.plans += full.bundles.len() + full.groups.len();
        self.skipped += full.skipped_bundles;
        self.dropped += full.dropped();
        for cand in &full.individuals {
            if cand.delta > min_improvement
                && let Some(uuid) = cand.uuids.first()
            {
                self.confirmed.insert(uuid.clone());
            }
        }
        if let Some(win) = &full.winner {
            self.applied += win.candidate.uuids.len();
            self.confirmed.extend(win.candidate.uuids.iter().cloned());
            if win.candidate.uuids.len() > self.best_cuts {
                self.best_cuts = win.candidate.uuids.len();
                self.best_delta = win.candidate.delta;
            }
        }
    }

    /// Render for [`crate::coverage::Winners`], with the pool still standing.
    fn finish(&self, carried: usize, est_ms_per_creature: Option<f64>) -> crate::coverage::Winners {
        crate::coverage::Winners {
            screened: self.screened,
            confirmed: self.confirmed.len(),
            applied: self.applied,
            carried,
            plans: self.plans,
            skipped: self.skipped,
            best_cuts: self.best_cuts,
            best_delta: self.best_delta,
            dropped: self.dropped,
            est_ms_per_creature: est_ms_per_creature.unwrap_or(0.0).round() as u64,
        }
    }
}

/// The `full-scoring …` line for one batch (Issue #54).
///
/// The old line — `keeping top 8 of 38 sampled winners by sample Δ for full
/// scoring` — read as though bundles had been truncated to eight too, which is
/// exactly what was happening and exactly what #45 was raised about. These
/// numbers are now separate: how many winners are scored **individually**, and
/// how many are offered to bundle construction.
fn full_scoring_line(max_full: Option<usize>, sampled: usize, carried: usize) -> String {
    let individuals = max_full.map_or(sampled, |cap| cap.min(sampled));
    let bundled = sampled + carried;
    if individuals < sampled {
        return format!(
            "full-scoring {individuals} of {sampled} sampled winners individually; bundling all {bundled}"
        );
    }
    if carried == 0 {
        return format!("full-scoring {sampled} sampled winners plus bundles");
    }
    format!(
        "full-scoring {sampled} sampled winners individually; bundling all {bundled} ({carried} carried)"
    )
}

/// What a whole ladder batch costs relative to one promotion-stage pass (#104).
///
/// `1.0` for the fixed-rate control; `0.0025 + 0.01 + 0.05` over `0.05` — 1.25 —
/// for the documented ladder, the price when nothing is rejected early.
fn batch_cost_multiple(ladder: &crate::screening::ScreenLadder) -> f64 {
    let promotion = ladder.promotion_rate();
    ladder.stages().iter().map(|s| s.rate).sum::<f64>() / promotion
}

/// The per-stage ladder line for one progressive screen (Issue #104).
///
/// The saving is the point, so it is stated rather than left to be derived:
/// what each rung cost in records and how many candidates it ended.
fn screen_ladder_line(screen: &crate::screening::ProgressiveScreen, candidates: usize) -> String {
    let rungs: Vec<String> = screen
        .stages
        .iter()
        .map(|s| {
            format!(
                "{:.4}%: {} in, {} rejected, {}ms",
                s.rate * 100.0,
                s.entered,
                s.rejected,
                s.ms
            )
        })
        .collect();
    let per_candidate = if candidates == 0 {
        0
    } else {
        screen.records_scored() / candidates as u64
    };
    let (clearly_worse, below_threshold) = screen.rejection_tally();
    format!(
        "ladder: {} | {} records over {candidates} candidate(s) ({per_candidate}/candidate); \
         rejected {clearly_worse} clearly-worse, {below_threshold} below-threshold",
        rungs.join(" -> "),
        screen.records_scored()
    )
}

/// The cohort-trim line (Issue #58) — a silent cap reads as "we tried
/// everything" when we did not.
fn budget_trim_line(
    remaining: std::time::Duration,
    per_creature_ms: f64,
    full: &FullOutcome,
) -> String {
    format!(
        "full: budget {}s, est {:.0}s/creature → {} of {} entries; dropped {} ({} individual, {} bundle)",
        remaining.as_secs(),
        per_creature_ms / 1000.0,
        full.entries(),
        full.entries() + full.dropped(),
        full.dropped(),
        full.dropped_individuals,
        full.dropped_bundles
    )
}

/// Drop pool members the incumbent no longer carries, keeping ranked order.
///
/// A member is kept only when it still proposes **after** the members ranked
/// above it — the same order a bundle applies them in — so a plan built from
/// what survives can never be voided by a cut that has gone stale.
fn standing_pool(
    pool: &[BundleMember],
    incumbent: &CreatureExport,
    stats: &ActivationStats,
    merges: &MergeIndex,
) -> Vec<BundleMember> {
    if pool.is_empty() {
        return Vec::new();
    }
    let uuids: Vec<String> = pool.iter().map(|m| m.uuid.clone()).collect();
    let (applied, _) = apply_available(incumbent, stats, merges, &uuids);
    let kept: HashSet<&str> = applied.iter().map(String::as_str).collect();
    pool.iter()
        .filter(|m| kept.contains(m.uuid.as_str()))
        .cloned()
        .collect()
}

/// Fold one cohort's individual verdicts into the carried-winner pool.
///
/// The kind to assume for `visit` when the transform that built it is not to
/// hand (Issue #136).
///
/// Two places file a record for a visit key without a candidate beside it: a
/// pool member whose sampled winner is no longer in the batch, and a member of
/// a winning bundle. Both have always assumed the single-neuron default. A
/// synapse visit key is not a neuron cut, so assuming one there would file an
/// edge key into the shared cache wearing a neuron transform's label — a cut
/// replay would rebuild as the wrong thing, which is exactly what keying the
/// cache by visit rather than by neuron is meant to prevent.
fn assumed_kind(visit: &str) -> CandidateKind {
    if crate::sweep::parse_synapse_key(visit).is_some() {
        CandidateKind::Synapse
    } else {
        CandidateKind::Ablation
    }
}

/// The latest verdict wins: a uuid measured at or below `min_improvement`
/// leaves, and an applied cut leaves because it is no longer on the creature.
fn update_pool(
    pool: &mut Vec<BundleMember>,
    sampled: &[SampledWinner],
    full: &FullOutcome,
    min_improvement: f64,
) {
    let applied: HashSet<&str> = full
        .winner
        .as_ref()
        .map(|w| w.candidate.uuids.iter().map(String::as_str).collect())
        .unwrap_or_default();
    for cand in &full.individuals {
        let Some(uuid) = cand.uuids.first() else {
            continue;
        };
        pool.retain(|m| m.uuid != *uuid);
        if applied.contains(uuid.as_str()) || cand.delta <= min_improvement {
            continue;
        }
        // The individual candidate for this uuid, never the group keyed on it
        // (#108): a pool member is a single cut, and a group's kind would
        // describe a different proposal entirely.
        let kind = sampled
            .iter()
            .find(|w| !w.candidate.is_group() && w.candidate.uuid == *uuid)
            .map_or_else(|| assumed_kind(uuid), |w| w.candidate.kind);
        pool.push(BundleMember {
            uuid: uuid.clone(),
            kind,
            delta: cand.delta,
        });
    }
    pool.sort_by(|a, b| {
        b.delta
            .partial_cmp(&a.delta)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.uuid.cmp(&b.uuid))
    });
    if pool.len() > MAX_CONFIRMED_POOL {
        let dropped = pool.len() - MAX_CONFIRMED_POOL;
        pool.truncate(MAX_CONFIRMED_POOL);
        log::detail(&format!(
            "pool: dropped {dropped} weakest confirmed winner(s); {MAX_CONFIRMED_POOL} carried"
        ));
    }
}

/// Discover correlated-neuron merge proposals for the creature in hand (#109).
///
/// Empty — and free — when `--merge-correlation` is absent, which is the
/// control every earlier issue ran. What the pass cost and found is logged
/// rather than assumed, including the buckets it declined to finish: a bounded
/// sweep reported as a complete one is how a partial search comes to read as
/// proof that nothing was there.
fn build_merge_index(config: &OckhamConfig, activation: &ActivationStats) -> MergeIndex {
    let Some(cfg) = config.merge_discovery() else {
        return MergeIndex::default();
    };
    let index = discover(activation, cfg);
    let DiscoveryReport {
        signed,
        unsignable,
        compared_pairs,
        correlated_pairs,
        proposals,
        band_bits,
        truncated_buckets,
        dropped_members,
        discovery_ms,
        ..
    } = index.report();
    log::info(&format!(
        "merge discovery: {proposals} proposal(s) from {signed} signed neuron(s); \
         {compared_pairs} pair(s) compared, {correlated_pairs} above |r|>={} \
         (bands of {band_bits} bits, {discovery_ms}ms)",
        cfg.min_correlation
    ));
    if unsignable > 0 {
        log::detail(&format!(
            "merge discovery: {unsignable} neuron(s) had no usable probe vector"
        ));
    }
    if truncated_buckets > 0 {
        log::detail(&format!(
            "merge discovery: {truncated_buckets} bucket(s) truncated; \
             {dropped_members} member(s) were not compared"
        ));
    }
    index
}

#[allow(clippy::too_many_arguments)]
fn ockham_loop(
    config: &OckhamConfig,
    clock: &dyn Clock,
    scorer: &dyn DirectoryScorer,
    corpus: &crate::corpus::CorpusInfo,
    mut incumbent: Incumbent,
    mut activation: ActivationStats,
    opening_score: f64,
    baseline_ms: u64,
    mut meta: CreatureMeta,
    baseline: &AuthoritativeBaseline,
    workspace: &std::path::Path,
    cancel: &CancelToken,
) -> Result<LoopOut, String> {
    let journal_path = config.output_dir.join("experiments.jsonl");
    // One corpus, one order (Issue #316): with no `--seed` the sweep seed is
    // derived from the training-corpus identity, so every run over the same
    // corpus walks the same exploration order and a new corpus scrambles it.
    let seed = config
        .seed
        .unwrap_or_else(|| crate::ordering::exploration_seed(&corpus.identity));
    let ordering = config.ordering_config();
    let started = clock.now();
    let opening_hidden = incumbent.hidden_neurons();
    log::info(&format!(
        "loop seed={seed} ({})  ordering={}  randomQuota={}  hidden={}  budget={}s  candidates={}",
        if config.seed.is_some() {
            "explicit"
        } else {
            "derived from the corpus identity"
        },
        ordering.strategy,
        ordering.random_quota,
        incumbent.hidden_neurons(),
        config.timeout.as_secs(),
        config.candidates
    ));

    let mut merges = build_merge_index(config, &activation);

    let replay_cfg = ReplayConfig {
        max: config.learnings_replay,
        retry_after_secs: crate::learnings::DEFAULT_RETRY_AFTER_SECS,
    };
    let mut store = None;
    let mut known = Vec::new();
    let mut screens: Vec<Screened> = Vec::new();
    // Latest screen time of each visit across every corpus epoch (Issue #316).
    // Scheduling evidence for the age stream only: it is never coverage, so it
    // cannot suppress a visit. Empty without a store or with unreadable screens.
    let mut lifetime_last_seen: HashMap<String, u64> = HashMap::new();
    // Complete passes the fleet had already recorded over this epoch when the
    // run opened (Issue #140). A floor for an epoch that predates the markers:
    // a pass that finished before they were filed left nothing to count.
    let mut epoch_passes_at_open = 0u64;
    // Markers this run actually got onto disk. Counted apart from `restarts`
    // because a store fault loses the marker but not the restart, and a pass
    // the fleet cannot read back must never be published as recorded.
    let mut passes_filed = 0u64;
    // Indexed before the epoch filter below, so the cumulative figures survive
    // a corpus change that resets current-epoch coverage to zero (Issue #102).
    let mut screen_history = crate::coverage::ScreenHistory::default();
    // Deliberately its own set, never merged into `known` (Issues #88, #101): a
    // verdict from another corpus may reorder the sweep and be replayed as a
    // hypothesis, and nothing else — it can neither suppress nor accept a cut.
    let mut prior_records: Vec<HistoricalLearning> = Vec::new();
    if let Some(dir) = &config.learnings_dir {
        let host = config.learnings_host.clone().unwrap_or_else(default_host);
        let s = LearningsStore::new(dir, corpus.identity.clone(), host.clone());
        match s.load() {
            Ok(records) => {
                log::info(&format!(
                    "learnings: {} record(s) from {} host={host}",
                    records.len(),
                    dir.display()
                ));
                known = records;
                store = Some(s);
            }
            Err(e) => log::warn(&format!(
                "learnings unreadable ({e}); continuing without cache"
            )),
        }
        // Coverage only — a screens fault must never stop pruning.
        if let Some(s) = store.as_ref() {
            match s.load_screens_reporting_gaps() {
                Ok(crate::learnings::LoadedScreens { records, skipped }) => {
                    // Coverage is authoritative only for the corpus it was
                    // measured against (#100): the whole history is read, and
                    // the epoch of the corpus in hand is what counts as
                    // coverage. Extending the training data therefore opens a
                    // fresh epoch at 0/hidden without losing a single record.
                    let history = records.len();
                    screen_history = crate::coverage::ScreenHistory::new(&records);
                    // A skipped legacy directory leaves the load `Ok` with
                    // records missing, so a visit with no record may have one
                    // there. Current-epoch coverage and pruning carry on; only
                    // the whole-history claims are withheld (Issue #317).
                    if !skipped.is_empty() {
                        screen_history = screen_history.with_gaps(format!(
                            "screen history incomplete: unreadable legacy screen records skipped: {}",
                            skipped.join(", ")
                        ));
                    }
                    lifetime_last_seen = crate::learnings::latest_screen_by_uuid(&records)
                        .into_iter()
                        .map(|(key, screened)| (key.to_string(), screened.unix_secs))
                        .collect();
                    let epoch = crate::learnings::current_epoch_screens(records, &corpus.identity);
                    log::info(&format!(
                        "screens: {} of {history} record(s) from {} are current-epoch \
                         coverage (corpus {}) host={host}",
                        epoch.len(),
                        dir.display(),
                        corpus.identity
                    ));
                    screens = epoch;
                }
                Err(e) => {
                    // The reason travels with the report, so the lifetime line
                    // says why its figures are missing (Issue #317).
                    screen_history = crate::coverage::ScreenHistory::unavailable(format!(
                        "screen records unreadable: {e}"
                    ));
                    log::warn(&format!(
                        "screen coverage unreadable ({e}); continuing without it"
                    ));
                }
            }
            // Completed passes over this epoch (Issue #140). Reporting only, so
            // an unreadable marker log costs the pass figures and nothing else
            // — it must never stop pruning.
            match s.load_passes() {
                Ok(markers) => {
                    epoch_passes_at_open =
                        crate::learnings::epoch_passes(&markers, &corpus.identity);
                    log::info(&format!(
                        "passes: {epoch_passes_at_open} complete sweep(s) recorded this epoch \
                         (corpus {}); working pass {}",
                        corpus.identity,
                        epoch_passes_at_open + 1
                    ));
                }
                Err(e) => log::warn(&format!(
                    "pass markers unreadable ({e}); continuing without the pass count"
                )),
            }
        }
        // Evidence, so a fault here costs the priority and the replay
        // hypotheses, and nothing else (#88, #101).
        if let Some(s) = store.as_ref()
            && config.old_corpus_first_enabled()
        {
            match s.load_prior_corpora() {
                Ok(records) => {
                    // Each epoch is named, not just counted: a corpus change
                    // adds evidence rather than losing it, and that is only
                    // visible if the log says which corpus taught what (#101).
                    let epochs = history_epochs(&records);
                    log::info(&format!(
                        "prior corpora: {} verdict(s) from {} across {} historical epoch(s), \
                         read as priority and replay hypotheses",
                        records.len(),
                        dir.display(),
                        epochs.len()
                    ));
                    for (identity, n) in &epochs {
                        log::detail(&format!("history: corpus {identity} — {n} verdict(s)"));
                    }
                    prior_records = records;
                }
                Err(e) => log::warn(&format!(
                    "prior-corpus verdicts unreadable ({e}); continuing without the priority \
                     or the historical replay hypotheses it carries"
                )),
            }
        }
    }
    let store = store.as_ref();
    // On only where there is a cache to have read old corpora from: without a
    // store the hint has no records and nothing to say about them.
    let prior = if store.is_some() && config.old_corpus_first_enabled() {
        PriorHint {
            enabled: true,
            records: &prior_records,
            corpus_identity: &corpus.identity,
            min_improvement: config.min_improvement,
        }
    } else {
        PriorHint::none()
    };

    // What the composite and learned rankings read beyond the creature (#107):
    // the fleet's own history as a prior, and a fitted model when one was
    // configured. Built once, borrowed by every sweep this run rebuilds.
    // Historical epochs only (#88, #101): a verdict this corpus has already
    // returned is current truth the sweep acts on elsewhere, not a prior, and
    // folding the two into one counter would leave neither the ranking nor the
    // training rows able to tell them apart.
    let evidence =
        crate::features::PriorEvidence::from_history(&prior_records, config.min_improvement);
    let model = match &config.ordering_model {
        Some(path) => Some(crate::model::PriorityModel::load(path)?),
        None => None,
    };
    if let Some(model) = &model {
        log::info(&format!(
            "ordering model: {} row(s), {} win(s), fitted by {} — ranking only (#107)",
            model.training().rows,
            model.training().wins,
            model.training().crate_version
        ));
    }
    let priority = crate::priority::PriorityContext::with(evidence, model);
    // A `learned` run whose model never loaded stops here rather than ranking
    // by something it was not asked for.
    let ordering = ordering.with_priority(&priority);
    ordering.validate_ranker()?;
    let candidate_log =
        config
            .candidate_log
            .as_deref()
            .map(|path| crate::telemetry::CandidateLog {
                path,
                stamp: crate::telemetry::RunStamp {
                    host: config.learnings_host.clone().unwrap_or_else(default_host),
                    corpus_identity: corpus.identity.clone(),
                    // Stamped per row from the incumbent the features were read
                    // from; an accept moves the incumbent mid-run.
                    creature_checksum: incumbent.checksum.clone(),
                    ordering: ordering.effective_strategy().name().to_string(),
                    seed,
                },
                evidence: &priority.evidence,
            });

    // Coverage is fleet state, so it reprioritises the sweep one layer above
    // the ordering strategies — after the identity above is already fixed.
    let unchecked_first = config.unchecked_first_enabled();
    // Classified against the store as read, before this run's own records are
    // merged into it at report time (Issue #317).
    let mut progress = crate::coverage::ScreenProgress::new(&screens).with_history(&screen_history);
    // Every visit this run's sweeps reached, for rebuilds with unchecked-first
    // off (Issue #316).
    let mut run_visited: HashSet<String> = HashSet::new();
    // How far each visit got, stage by stage (Issue #162). `progress` counts
    // the visits themselves, so the funnel head is taken from it at the end
    // rather than counted twice here.
    let mut funnel = crate::throughput::Funnel::default();
    // Feasibility-scan state (Issue #321). The index is rebuilt per incumbent;
    // `scan_covered` names the visits the scan's predictions already cover —
    // the sweep walks past them and the run proposes them best-first from the
    // index instead. `scan_checksum` is what invalidates both after an accept.
    let mut scan_index: Option<crate::scan::ScanIndex> = None;
    let mut scan_covered: HashSet<String> = HashSet::new();
    let mut scan_checksum: Option<String> = None;
    let mut last_scan_ms: Option<u64> = None;
    // The block size the records below name (Issue #321 attribution): `Some`
    // exactly when the scan runs, so every screen and verdict filed carries
    // the value GRQ rotated in for this run.
    let scan_block_records = config.scan.then_some(config.scan_block_records);
    // Predicted-vs-scored rows this run produced, filed at the end.
    let mut scan_calibration: Vec<serde_json::Value> = Vec::new();
    let mut sweep = fresh_sweep(
        &incumbent.creature,
        &activation,
        seed,
        ordering,
        unchecked_first,
        &screens,
        &prior,
        &lifetime_last_seen,
        &HashSet::new(),
    );
    journal::append(
        &journal_path,
        &Event::Start {
            seed,
            ordering: ordering.strategy,
            ordering_random_quota: ordering.random_quota,
            permutation_identity: sweep.permutation_identity.clone(),
            unchecked_first: sweep.unchecked_first,
            old_corpus_first: sweep.old_corpus_first,
            synapse_visits_deferred: sweep.synapse_visits_deferred,
            hidden: incumbent.hidden_neurons(),
            synapses: incumbent.creature.synapses.len(),
            opening_score,
        },
    )?;

    let deadline = clock.now() + config.timeout;
    let mut accepts = 0u64;
    let mut experiments = 0u64;
    let mut consecutive_fail = 0u32;
    let mut batch_idx = 0u64;
    let mut current_score = opening_score;
    // The loop can only fall out of its `while` when the creature has no hidden
    // neurons left, either because it opened that way or because accepts pruned
    // the last one. Every other exit sets its own reason and breaks. The
    // "exhausted" reason is retired (Issue #77): an exhausted sweep restarts,
    // so it can never be why a run stopped.
    let mut stop_reason = "no-hidden".to_string();
    // Sweep-restart bookkeeping (Issue #77). `pass_candidates` counts what the
    // current permutation proposed, so a pass that proposed nothing stops the
    // run instead of restarting into the same nothing.
    let mut restarts = 0u64;
    let mut pass_candidates = 0usize;
    let mut screened_batches = 0u64;
    let mut replay_done = false;
    // A replay pass is followed by one sweep batch before the next pass, so a
    // long list of old-corpus ranked-edge hypotheses (each scored alone, one
    // per pass) cannot spend the whole chunk (Issue #316).
    let mut replay_waits = false;
    let mut replay_skipped = HashSet::new();
    // A replay accept ends the search, not the run's coverage duty (Issue #91).
    // While this is set the run keeps screening on the budget the accept left
    // behind — no more replay, no more full scoring, no more accepts — and
    // `stop_reason` already names the accept that ended the search. A search
    // accept never sets this: since Issue #96 it restarts the sweep and the
    // search runs on to the budget.
    let mut coverage_tail = false;
    let mut tail_batches = 0u64;
    let mut tail_screened = 0usize;
    // What ended the tail, journalled separately because `stop_reason` keeps
    // naming the accept that ended the search (Issue #91). Empty until a
    // benign end is reached; a fault fills it from `stop_reason` instead.
    let mut tail_end = String::new();
    // The last accept's check-in tag, so a tail can re-stamp it with the
    // coverage the run finished on rather than the coverage at the cut (#91).
    let mut last_accept: Option<StampedAccept> = None;
    // In-run state, deliberately not seeded from the cache: cross-run memory is
    // the learnings store's job (Issues #56, #57).
    let mut pool: Vec<BundleMember> = Vec::new();
    // Neighbourhood memberships this run has already screened (Issue #108).
    // Generation is deterministic, so without this the same best-ranked groups
    // would be re-proposed and re-screened every batch until the deadline. It
    // is cleared on every accept: the incumbent those verdicts were measured
    // against no longer exists.
    let mut tried_groups: HashSet<String> = HashSet::new();
    // Resolved once: the ladder is the same every batch, and an unresolvable
    // one must stop the run rather than quietly screen at some other rate.
    let ladder = config.screen_ladder()?;
    // The promotion stage is the screen's dominant rate, and the ladder's cost
    // is converted to it, so the cost model has one rate to reason in. The
    // multiple is what a whole batch costs relative to one promotion-stage
    // pass, which is what sizes the pre-measurement screening reserve (#104).
    let mut cost = CostModel::new(
        ladder.as_ref().map(|l| l.promotion_rate()),
        ladder.as_ref().map_or(1.0, batch_cost_multiple),
    );
    // The opening baseline is a real full-corpus score of one creature, so the
    // screening reserve has a measurement to size itself from before the first
    // cohort has run (Issue #77).
    cost.observe_baseline(baseline_ms);
    cost.confirms = scorer.without_cohort().is_some();
    let mut tally = WinnerTally::default();

    // Every visit, not every hidden neuron (#138): a creature with no hidden
    // neurons left can still carry a redundant edge, and a lone synapse cut is
    // an accept like any other.
    while incumbent.has_visits() {
        if cancel.is_cancelled() {
            stop_reason = "cancelled".into();
            break;
        }
        // A coverage tail keeps the reason the replay accept set: running out
        // of budget or of experiments is how a tail is meant to end, and the
        // fact worth reporting as the run's stop is still the accept that
        // ended the search. What ended the tail is not lost — it is journalled
        // as its own `coverageTail` record. A fault — cancellation, a broken
        // scorer — overrides the stop reason as well.
        if clock.now() >= deadline {
            if coverage_tail {
                tail_end = "timeout".into();
            } else {
                stop_reason = "timeout".into();
            }
            break;
        }
        if let Some(max) = config.max_experiments
            && experiments >= max
        {
            if coverage_tail {
                tail_end = "max-experiments".into();
            } else {
                stop_reason = "max-experiments".into();
            }
            break;
        }

        // One screening batch is reserved from the wall clock (Issue #77).
        // Replay spends the budget on the creature; the reserve spends it on
        // coverage, and once the budget is down to a single batch and this run
        // has screened nothing, coverage wins. See `reserve_stands` for why the
        // reserve is one batch and not a share of the budget.
        let reserving = reserve_stands(
            &cost,
            config,
            deadline.saturating_duration_since(clock.now()),
            screened_batches,
        );
        // Silent in a coverage tail: the replay stage is already standing down
        // there, so the reserve has nothing left to stand down (#91).
        if reserving && !replay_done && !coverage_tail {
            log::info(&format!(
                "budget down to its last screening batch; standing the replay stage down so \
                 this run advances coverage (#77): {} newly screened so far",
                progress.count()
            ));
        }
        if !replay_done && !reserving && !coverage_tail && !replay_waits {
            replay_waits = true;
            // A confirmed win on a tagged uuid replays like any other (#63):
            // a tag describes where a neuron came from, it does not earn it a
            // place.
            // Accepted cuts and confirmed-but-unapplied ones, best measured
            // delta first (Issue #57): the largest-first plans below then drop
            // the weakest members rather than the most recently filed.
            let mut ranked = ranked_confirmed(&known, &incumbent.creature, config.min_improvement);
            // Then the previous epochs' winners, as hypotheses (Issue #101): a
            // cut an older corpus confirmed is the best guess the fleet has
            // about the new one. They rank behind this corpus's own evidence
            // because that evidence was measured against the data in hand, and
            // every one of them is re-scored below before anything is accepted.
            let historical: HashSet<String> = if prior.enabled {
                let hypotheses = historical_replay(
                    prior.records,
                    &known,
                    &incumbent.creature,
                    config.min_improvement,
                );
                let uuids = hypotheses.iter().map(|c| c.uuid.clone()).collect();
                ranked.extend(hypotheses);
                uuids
            } else {
                HashSet::new()
            };
            let replayable: Vec<crate::learnings::ConfirmedWin> = ranked
                .into_iter()
                .filter(|c| !replay_skipped.contains(&c.uuid))
                .take(replay_cap(replay_cfg.max))
                .collect();
            let this_corpus: Vec<&crate::learnings::ConfirmedWin> = replayable
                .iter()
                .filter(|c| !historical.contains(&c.uuid))
                .collect();
            let accepted_only = this_corpus.iter().filter(|c| c.accepted).count();
            let confirmed_only = this_corpus.len() - accepted_only;
            let from_history = replayable.len() - this_corpus.len();
            let wins: Vec<String> = replayable.into_iter().map(|c| c.uuid).collect();
            // An accepted neighbourhood is replayed as the group it was
            // (Issue #108). Its members carry no individual verdict — the
            // scorer never judged them apart — so replaying them one at a time
            // asks the very question the group was proposed to get past. Only a
            // run that offers group cuts replays them: a control run must stay
            // a control run whatever the shared cache holds.
            let group_plans: Vec<Vec<String>> = if config.group_cuts {
                crate::learnings::confirmed_groups(
                    &known,
                    &incumbent.creature,
                    config.min_improvement,
                )
            } else {
                Vec::new()
            };
            if wins.is_empty() && group_plans.is_empty() {
                replay_done = true;
                continue;
            }
            // A replayed verdict is rebuilt as the transform it was judged as
            // (#109): only the uuids the cache recorded as merges may re-derive
            // a merge here, or an accepted ablation would come back as a
            // different cut wearing the winner's uuid.
            let replay_merges =
                merges.restricted_to(&crate::learnings::merge_wins(&known, &incumbent.creature));
            let (applied, _) =
                apply_available(&incumbent.creature, &activation, &replay_merges, &wins);
            for u in &wins {
                if !applied.iter().any(|a| a == u) {
                    replay_skipped.insert(u.clone());
                }
            }
            if applied.is_empty() && group_plans.is_empty() {
                replay_done = true;
                continue;
            }
            // A replayed ranked edge (Issue #308) is judged as it was found: on
            // its own, at the strictly-higher floor, never inside a combined
            // plan. Rebuilt with `RankedEdges::product`, the same owner the
            // search loop reads, so an accept below `--min-improvement` is not
            // re-judged at the floor and filed as a seven-day failure.
            let range_products: HashMap<String, f64> = {
                let edges = crate::ordering::RankedEdges::new(&incumbent.creature, &activation);
                applied
                    .iter()
                    .filter_map(|u| {
                        let (from, to) = crate::sweep::parse_synapse_key(u)?;
                        Some((u.clone(), edges.product(from, to)?))
                    })
                    .collect()
            };
            let (ranked_applied, bare_applied, plain_applied) =
                split_replay_wins(&applied, &range_products);
            // The count covers every win that replays across the passes; a ranked edge is scored alone, so the rest wait for a later pass.
            log::info(&format!(
                "replay: {} of {} known win(s) still on incumbent ({accepted_only} applied elsewhere, {confirmed_only} confirmed only, {from_history} from older corpus epochs — re-scored here)",
                applied.len(),
                wins.len()
            ));
            if !ranked_applied.is_empty() {
                log::detail(&format!(
                    "replay: {} ranked edge(s), each scored alone in its own cohort",
                    ranked_applied.len()
                ));
            }
            // One ranked edge per cohort, with nothing else beside it: a cohort
            // names one winner and files every other individual `Rejected` with
            // its own delta, so a second ranked edge that gained 1e-8 would be
            // filed under the floor and suppressed for seven days, as would one
            // that lost to a combined plan. The edges left over replay in the
            // passes that follow, each in its own cohort.
            let lone_ranked: Option<&String> = ranked_applied.first();
            let plans = if lone_ranked.is_some() {
                Vec::new()
            } else {
                replay_plans(&plain_applied)
            };
            let group_plans: Vec<Vec<String>> = if lone_ranked.is_some() {
                Vec::new()
            } else {
                group_plans
            };
            if plans.len() > 1 {
                log::detail(&format!(
                    "replay: combined plan plus {} shrink step(s), smallest {} cut(s)",
                    plans.len() - 1,
                    plans.last().map_or(0, Vec::len)
                ));
            }
            // Scored as individuals: the lone ranked edge, or the one plain win
            // when there is nothing to combine it with.
            let mut singles: Vec<&String> = lone_ranked.into_iter().collect();
            if lone_ranked.is_none() {
                singles.extend(bare_applied.iter());
                if plans.is_empty() {
                    singles.extend(plain_applied.iter());
                }
            }
            let mut sampled: Vec<SampledWinner> = Vec::new();
            for uuid in singles {
                match propose(&incumbent.creature, &activation, &replay_merges, uuid) {
                    Ok(proposed) => sampled.push(SampledWinner {
                        candidate: SweepCandidate {
                            members: vec![uuid.clone()],
                            uuid: uuid.clone(),
                            permutation_index: 0,
                            kind: proposed.kind,
                            merged_with: proposed.merged_with,
                            from_uuid: proposed.from_uuid,
                            to_uuid: proposed.to_uuid,
                            weight: proposed.weight,
                            prune: proposed.prune,
                            range_product: range_products.get(uuid).copied(),
                            stem: "r000".into(),
                            creature: proposed.creature,
                        },
                        score: 0.0,
                        baseline_score: 0.0,
                        delta: 1.0,
                    }),
                    Err(reason) => {
                        log::detail(&format!("replay: skip {uuid}: {reason}"));
                        replay_skipped.insert(uuid.clone());
                    }
                }
            }
            if sampled.is_empty() && plans.is_empty() && group_plans.is_empty() {
                continue;
            }
            // Replay is not sized by `--max-full`: after Issue #54 that flag
            // caps individual scoring in the search loop, and using it for a
            // replay probe was always a conflation. Nor is the replay cohort
            // trimmed to the wall clock (Issue #58): it runs first, with the
            // whole budget in front of it, and `MAX_REPLAY_PLANS` plus
            // `REPLAY_PROBE_LIMIT` already bound it.
            let probe_n = REPLAY_PROBE_LIMIT.min(plain_applied.len());
            experiments += 1;
            let mut extra_plans = plans;
            if !group_plans.is_empty() {
                log::info(&format!(
                    "replay: {} accepted neighbourhood(s) still whole on the incumbent",
                    group_plans.len()
                ));
            }
            match evaluate_full(
                clock,
                scorer,
                &config.training_data,
                &incumbent.creature,
                &activation,
                &sampled,
                FullConfig {
                    min_improvement: config.min_improvement,
                    dir: &workspace.join(format!("replay-{experiments}")),
                    best_path: Some(&config.output_dir.join("best.json")),
                    extra_plans: &extra_plans,
                    group_plans: &group_plans,
                    max_individuals: None,
                    pool: &[],
                    max_entries: None,
                    merges: &merges,
                },
            ) {
                Ok(full) => {
                    consecutive_fail = 0;
                    cost.observe_full(full.full_ms, full.entries());
                    if let Some(ms) = full.confirm_ms {
                        cost.observe_confirm(ms);
                    }
                    tally.observe(&full, config.min_improvement);
                    journal_full(&journal_path, &full, clock, started)?;
                    // The probe covers the plain wins only: a lone ranked edge
                    // or the bare deletions scored beside the plans do not
                    // stand in for them.
                    if full.winner.is_none()
                        && lone_ranked.is_none()
                        && sampled
                            .iter()
                            .all(|w| crate::sweep::is_bare_deletion_key(&w.candidate.uuid))
                        && plain_applied.len() > 1
                    {
                        log::info(&format!(
                            "replay: every plan missed; probing {probe_n} known win(s) individually"
                        ));
                        let mut probe = Vec::new();
                        for uuid in plain_applied.iter().take(probe_n) {
                            match propose(&incumbent.creature, &activation, &merges, uuid) {
                                Ok(proposed) => probe.push(SampledWinner {
                                    candidate: SweepCandidate {
                                        members: vec![uuid.clone()],
                                        uuid: uuid.clone(),
                                        permutation_index: 0,
                                        kind: proposed.kind,
                                        merged_with: proposed.merged_with,
                                        from_uuid: proposed.from_uuid,
                                        to_uuid: proposed.to_uuid,
                                        weight: proposed.weight,
                                        prune: proposed.prune,
                                        range_product: None,
                                        stem: "r000".into(),
                                        creature: proposed.creature,
                                    },
                                    score: 0.0,
                                    baseline_score: 0.0,
                                    delta: 1.0,
                                }),
                                Err(reason) => {
                                    log::detail(&format!("replay: skip {uuid}: {reason}"));
                                    replay_skipped.insert(uuid.clone());
                                }
                            }
                        }
                        if probe.is_empty() {
                            continue;
                        }
                        experiments += 1;
                        extra_plans = Vec::new();
                        match evaluate_full(
                            clock,
                            scorer,
                            &config.training_data,
                            &incumbent.creature,
                            &activation,
                            &probe,
                            FullConfig {
                                min_improvement: config.min_improvement,
                                dir: &workspace.join(format!("replay-{experiments}")),
                                best_path: Some(&config.output_dir.join("best.json")),
                                extra_plans: &extra_plans,
                                group_plans: &[],
                                max_individuals: None,
                                pool: &[],
                                max_entries: None,
                                merges: &merges,
                            },
                        ) {
                            Ok(probe_full) => {
                                consecutive_fail = 0;
                                cost.observe_full(probe_full.full_ms, probe_full.entries());
                                if let Some(ms) = probe_full.confirm_ms {
                                    cost.observe_confirm(ms);
                                }
                                tally.observe(&probe_full, config.min_improvement);
                                journal_full(&journal_path, &probe_full, clock, started)?;
                                // The probes are the honest per-uuid measurement
                                // of a replayed win: one that has stopped paying
                                // files a negative delta here and stops being
                                // replayed (Issue #57).
                                file_full_outcome(
                                    store,
                                    &mut known,
                                    &probe,
                                    &probe_full,
                                    scan_block_records,
                                );
                                if let Some(win) = probe_full.winner {
                                    last_accept = Some(apply_local_win(
                                        config,
                                        corpus,
                                        workspace,
                                        &mut meta,
                                        &mut incumbent,
                                        &mut activation,
                                        &mut merges,
                                        &mut accepts,
                                        experiments,
                                        opening_score,
                                        &mut current_score,
                                        win,
                                        "replay",
                                        store.map(|_| screens.as_slice()),
                                        opening_hidden,
                                    )?);
                                    stop_reason = "replay-accepts".into();
                                    if !open_coverage_tail(
                                        &incumbent,
                                        &activation,
                                        &merges,
                                        seed,
                                        ordering,
                                        unchecked_first,
                                        &screens,
                                        &prior,
                                        &lifetime_last_seen,
                                        &run_visited,
                                        clock,
                                        deadline,
                                        store.is_some(),
                                        ladder.is_some(),
                                        &stop_reason,
                                        &mut sweep,
                                        &mut pool,
                                        &mut pass_candidates,
                                    ) {
                                        break;
                                    }
                                    coverage_tail = true;
                                }
                                continue;
                            }
                            Err(e) => {
                                consecutive_fail += 1;
                                log::warn(&format!("replay probe failed: {e}"));
                                if consecutive_fail >= config.max_consecutive_scorer_failures {
                                    stop_reason = "scorer-failures".into();
                                    break;
                                }
                                continue;
                            }
                        }
                    }
                    file_full_outcome(store, &mut known, &sampled, &full, scan_block_records);
                    if let Some(win) = full.winner {
                        last_accept = Some(apply_local_win(
                            config,
                            corpus,
                            workspace,
                            &mut meta,
                            &mut incumbent,
                            &mut activation,
                            &mut merges,
                            &mut accepts,
                            experiments,
                            opening_score,
                            &mut current_score,
                            win,
                            "replay",
                            store.map(|_| screens.as_slice()),
                            opening_hidden,
                        )?);
                        stop_reason = "replay-accepts".into();
                        if !open_coverage_tail(
                            &incumbent,
                            &activation,
                            &merges,
                            seed,
                            ordering,
                            unchecked_first,
                            &screens,
                            &prior,
                            &lifetime_last_seen,
                            &run_visited,
                            clock,
                            deadline,
                            store.is_some(),
                            ladder.is_some(),
                            &stop_reason,
                            &mut sweep,
                            &mut pool,
                            &mut pass_candidates,
                        ) {
                            break;
                        }
                        coverage_tail = true;
                    }
                    continue;
                }
                Err(e) => {
                    consecutive_fail += 1;
                    log::warn(&format!("replay full score failed: {e}"));
                    if consecutive_fail >= config.max_consecutive_scorer_failures {
                        stop_reason = "scorer-failures".into();
                        break;
                    }
                    continue;
                }
            }
        }

        // An exhausted sweep is rebuilt, never idled on (Issue #77). Before
        // this it ended the run with the stop reason `exhausted`: the budget
        // left went unused, and a creature the fleet had worked all the way
        // through stopped being screened rather than recycling its stalest
        // neurons.
        //
        // `prefer_unchecked` already orders a fresh permutation unchecked
        // first, then stalest-screened first, so a creature that is 100%
        // screened rolls straight into re-screening its stalest neurons.
        if sweep.exhausted() {
            if pass_candidates == 0 {
                // A whole permutation that proposed nothing would restart into
                // exactly the same nothing. Stop with a reason instead. When
                // the feasibility scan ran, "nothing proposed" means the scan
                // estimated every visit and none cleared `--min-improvement`:
                // that is a completed exact search, not a defect (#321).
                let scan_done = scan_index
                    .as_ref()
                    .is_some_and(|s| s.exhausted(config.min_improvement));
                log::warn(&format!(
                    "sweep: a whole pass over {} hidden neuron(s) produced no candidate — every \
                     visit was skipped as a known failure or could not propose; stopping",
                    incumbent.hidden_neurons()
                ));
                if coverage_tail {
                    tail_end = "no-candidates".into();
                } else {
                    stop_reason = if scan_done {
                        "scan-complete".into()
                    } else {
                        "no-candidates".into()
                    };
                }
                break;
            }
            restarts += 1;
            pass_candidates = 0;
            sweep = fresh_sweep(
                &incumbent.creature,
                &activation,
                seed,
                ordering,
                unchecked_first,
                &screens,
                &prior,
                &lifetime_last_seen,
                &run_visited,
            );
            log::info(&format!(
                "sweep exhausted over {} hidden neuron(s); restart {restarts}, {} newly screened so far",
                incumbent.hidden_neurons(),
                progress.count()
            ));
            // The pass that just finished is recorded where it outlives the run
            // (Issue #140): the journal is this host's own, and the fleet-facing
            // question is how many complete passes this epoch has had. A store
            // fault warns and loses the marker rather than the pruning.
            if let Some(store) = store.as_ref() {
                match store.append_pass(&store.pass_marker(restarts, incumbent.hidden_neurons())) {
                    Ok(()) => passes_filed += 1,
                    Err(e) => log::warn(&format!("pass marker not written: {e}")),
                }
            }
            journal::append(
                &journal_path,
                &Event::SweepRestart {
                    restarts,
                    hidden: incumbent.hidden_neurons(),
                    newly_screened: progress.count(),
                },
            )?;
            continue;
        }

        let mut avoid = known_failures(
            &known,
            &incumbent.creature,
            replay_cfg,
            crate::incumbent::now_unix(),
            config.min_improvement,
        );
        if !avoid.is_empty() {
            log::detail(&format!(
                "learnings: skipping {} known failure(s)",
                avoid.len()
            ));
        }
        // The scan queue proposes over known failures only: scan-covered
        // visits are exactly what it proposes, so they cannot be in its avoid.
        let avoid_proposals = avoid.clone();

        // The feasibility scan runs once per incumbent, after replay applied
        // its wins and before any batch fill: predictions are per-creature,
        // and the proposals they rank are only valid while the incumbent they
        // were computed over still stands (Issue #321).
        if config.scan && scan_checksum.as_deref() != Some(&incumbent.checksum) {
            let remaining = deadline.saturating_duration_since(clock.now());
            let rerun_floor = last_scan_ms.map(|ms| {
                std::time::Duration::from_millis(ms.saturating_mul(2))
                    .saturating_add(std::time::Duration::from_secs(30))
            });
            if rerun_floor.is_some_and(|floor| remaining < floor) {
                // The predictions describe a creature that no longer stands;
                // they must not propose for the new one.
                scan_index = None;
                scan_covered.clear();
                scan_checksum = None;
                log::warn(&format!(
                    "scan: {}s left is too small to re-scan {} after the accept; continuing \
                     on the sampled sweep",
                    remaining.as_secs(),
                    incumbent.short_checksum()
                ));
            } else {
                // The scorer's verdict on the creature being scanned: the last
                // accept's once there is one, the opening baseline until then.
                let (scored_error, scored_penalty) = last_accept
                    .as_ref()
                    .map_or((baseline.error, baseline.complexity_penalty), |accept| {
                        (accept.error, accept.complexity_penalty)
                    });
                let (index, covered, scan_ms) = match run_feasibility_scan(
                    config,
                    clock,
                    &incumbent,
                    &activation,
                    &merges,
                    corpus,
                    scored_error,
                    scored_penalty,
                    baseline.cost_name.as_deref(),
                    &known,
                    store,
                    &mut screens,
                    &mut progress,
                    &mut funnel,
                    &journal_path,
                    workspace,
                    cancel,
                    deadline,
                )? {
                    Ok(scanned) => scanned,
                    Err(stop) => {
                        // Cancelled or past the deadline mid-scan: end the run the
                        // way the loop's own checks do, so best.json and the
                        // reports are written. A deadline in a coverage tail is
                        // journalled as the tail's end, as the loop's check does.
                        if stop == "timeout" && coverage_tail {
                            tail_end = stop.into();
                        } else {
                            stop_reason = stop.into();
                        }
                        break;
                    }
                };
                scan_index = Some(index);
                scan_covered = covered;
                scan_checksum = Some(incumbent.checksum.clone());
                last_scan_ms = Some(scan_ms);
            }
        }
        // Scan-covered visits are already checked under `estimated`: the sweep
        // walks past them, and the scan queue proposes them instead.
        avoid.extend(scan_covered.iter().cloned());
        // Tagged neurons are candidates like any other (#63); `meta.neuron_tags`
        // is still read below for the informational coverage count.
        // A ranked edge (Issue #308) is a batch of its own, so its screen and
        // full cohort carry nothing else. The coverage tail full-scores nothing,
        // so a singleton batch there would only waste screen calls.
        // The scan's proposals, best first, go straight to full scoring: the
        // exact prediction has already screened them, and only the scorer can
        // settle them (Issue #321). A proposal the razor refuses is logged and
        // left covered by its `estimated` record; the sweep's own walk would
        // have filed the same refusal.
        let mut scan_winners: Vec<SampledWinner> = Vec::new();
        if !coverage_tail && let Some(scan) = scan_index.as_mut() {
            while scan_winners.len() < config.candidates {
                let Some(uuid) = scan.next_proposal(config.min_improvement, &avoid_proposals)
                else {
                    break;
                };
                scan.mark_proposed(&uuid);
                match crate::sweep::propose(&incumbent.creature, &activation, &merges, &uuid) {
                    Ok(proposed) => {
                        let pred = scan.prediction(&uuid).expect("proposed from the index");
                        scan_winners.push(SampledWinner {
                            candidate: SweepCandidate {
                                members: vec![uuid.clone()],
                                uuid,
                                permutation_index: 0,
                                kind: proposed.kind,
                                merged_with: proposed.merged_with,
                                from_uuid: proposed.from_uuid,
                                to_uuid: proposed.to_uuid,
                                weight: proposed.weight,
                                prune: proposed.prune,
                                range_product: None,
                                stem: format!("s{:03}", scan_winners.len()),
                                creature: proposed.creature,
                            },
                            score: current_score + pred.delta_score,
                            baseline_score: current_score,
                            delta: pred.delta_score,
                        });
                    }
                    Err(blocked) => {
                        log::detail(&format!(
                            "scan: proposal {uuid} refused by the razor: {}",
                            blocked.detail
                        ));
                    }
                }
            }
        }
        let scan_batch = !scan_winners.is_empty();
        if scan_batch {
            log::info(&format!(
                "batch {batch_idx}: {} scan proposal(s) to full scoring (predicted Δ, best first)",
                scan_winners.len()
            ));
        }
        let (mut candidates, skips) = if scan_batch {
            (Vec::new(), Vec::new())
        } else if coverage_tail {
            sweep.fill_batch_avoiding(
                &incumbent.creature,
                &activation,
                &merges,
                config.candidates,
                &avoid,
            )
        } else {
            sweep.fill_batch_ranked_alone(
                &incumbent.creature,
                &activation,
                &merges,
                config.candidates,
                &avoid,
            )
        };
        pass_candidates += candidates.len();
        replay_waits = false;
        // What the sweep reached, whatever came of it (Issue #140). Filing a
        // screen record is not the same as visiting: a revisit files nothing,
        // so counted from the records alone a run re-screening a finished
        // creature looks idle. Counted here, before the group proposals below
        // join the batch: a group is a proposal about a neighbourhood, not a
        // sweep visit, which is why it files no screen record either.
        for uuid in candidates
            .iter()
            .map(|c| c.uuid.as_str())
            .chain(skips.iter().map(|s| s.uuid.as_str()))
        {
            progress.visit(uuid);
            run_visited.insert(uuid.to_string());
        }
        // The same walk, split by how far it got (Issue #162): a visit the
        // razor could build nothing from cost no scorer time and is counted
        // apart from the candidates it did construct. Counted here, before the
        // group proposals below join the batch, for the same reason the visits
        // above are — a neighbourhood is not a sweep visit.
        for skip in &skips {
            let kind = crate::throughput::VisitKind::of_visit(&skip.uuid);
            // The same split `skip_try` files below: a known failure was
            // proposed, scored and judged on an earlier run, so it is skipped
            // rather than blocked, and counting it as blocked would report
            // proposable structure as unproposable (#162). A scan-covered
            // visit was counted when the scan estimated it (Issue #321), so
            // the walk past it counts nothing here.
            if scan_covered.contains(&skip.uuid) {
            } else if skip.reason == crate::sweep::KNOWN_FAILURE_REASON && skip.blocked.is_none() {
                funnel.record_judged(kind);
            } else {
                funnel.record_blocked(kind);
            }
        }
        for candidate in &candidates {
            funnel.record_proposed(crate::throughput::VisitKind::of_visit(&candidate.uuid));
        }
        // Structural neighbourhood proposals ride the same batch (Issue #108):
        // a chain or a low-fan-out branch that no single-neuron cut can expose,
        // screened and scored exactly like every other candidate. They are
        // *extra* candidates, not sweep visits — the permutation and the
        // coverage it drives are untouched, because a group screen says nothing
        // about whether its members are removable one at a time.
        let mut group_candidates = 0usize;
        // Never beside a ranked edge (Issue #308) or a scan batch: the scan's
        // candidates ride their own cohort.
        if config.group_cuts && !scan_batch && candidates.iter().all(|c| c.range_product.is_none())
        {
            let groups = crate::neighbourhood::group_batch(
                &incumbent.creature,
                &activation,
                config.neighbourhood_config(),
                &tried_groups,
            );
            if !groups.blocked.is_empty() {
                log::detail(&format!(
                    "groups: {} of {} proposal(s) refused: {}",
                    groups.blocked.len(),
                    groups.considered(),
                    groups
                        .blocked
                        .iter()
                        .map(|r| format!("{}: {}", r.members.join(" + "), r.reason))
                        .collect::<Vec<_>>()
                        .join("; ")
                ));
            }
            group_candidates = groups.candidates.len();
            // A refusal is remembered too: the generator is deterministic, so
            // an unbuildable neighbourhood would otherwise be re-proposed and
            // re-refused on every batch to the deadline (#108).
            for refused in &groups.blocked {
                tried_groups.insert(crate::neighbourhood::group_key(&refused.members));
            }
            for built in groups.candidates {
                tried_groups.insert(crate::neighbourhood::group_key(&built.candidate.members));
                // Both halves of what this proposal removes, by name: the cuts
                // the razor chose and the structure that choice stranded
                // (Issue #108). Counts alone cannot say which neurons went.
                let cascade = if built.cascade.is_empty() {
                    String::from("none")
                } else {
                    built.cascade.join(", ")
                };
                log::detail(&format!(
                    "group: cut {} ({} neurons); cleanup cascade: {cascade}",
                    built.candidate.members.join(" + "),
                    built.candidate.members.len(),
                ));
                candidates.push(built.candidate);
            }
        }
        let candidates = candidates;
        let remaining_s = deadline.saturating_duration_since(clock.now()).as_secs();
        log::info(&format!(
            "batch {batch_idx}: {} candidates ({group_candidates} group), {} skipped, \
             {} hidden left, {remaining_s}s remaining",
            candidates.len(),
            skips.len(),
            sweep.remaining()
        ));
        journal::append(
            &journal_path,
            &Event::Batch {
                batch: batch_idx,
                candidates: if scan_batch {
                    scan_winners.len()
                } else {
                    candidates.len()
                },
                skipped: skips.len(),
                remaining: sweep.remaining(),
            },
        )?;
        // Every visit is coverage, candidate or not (Issue #93). A neuron the
        // razor cannot propose anything for — it feeds an aggregate squash, or
        // carries a typed synapse — is most of a forest-heavy creature, and
        // while those visits filed nothing the numerator was pinned to the
        // prunable minority and fell by one on every accepted cut.
        //
        // A uuid this run has already filed a record for is not filed again:
        // nothing was scored, so the second record would carry no new fact —
        // just another line in a log every host reads end to end on every run.
        // A record another host files concurrently is deduplicated by uuid when
        // coverage is counted, so the figures stand either way.
        if !skips.is_empty() {
            log::detail(&format!("skips: {}", skip_reason_tally(&skips)));
        }
        let visits: Vec<ScreenTry<'_>> = skips
            .iter()
            .filter(|s| !progress.seen(&s.uuid))
            .map(skip_try)
            .collect();
        if candidates.is_empty() && !scan_batch {
            if !visits.is_empty() {
                file_batch_screens(
                    store,
                    &mut screens,
                    &mut progress,
                    &visits,
                    &journal_path,
                    batch_idx,
                    scan_block_records,
                )?;
            }
            batch_idx += 1;
            experiments += 1;
            continue;
        }

        let batch_size = candidates.len();
        // Candidates that entered the sampled screen (Issue #162), counted on
        // entry so a screen the scorer lost still shows the wall clock it
        // cost. With screening off there is no sampled stage to count: those
        // candidates go straight to full scoring, and the full-scored stage is
        // what moves.
        if ladder.is_some() {
            for candidate in candidates.iter().filter(|c| !c.is_group()) {
                funnel.record_sample_screened(crate::throughput::VisitKind::of_visit(
                    &candidate.uuid,
                ));
            }
        }
        let sampled = if scan_batch {
            // The scan's exact prediction already screened these; nothing
            // enters the screen cache twice (the estimated records stand).
            scan_winners
        } else if let Some(ladder) = &ladder {
            match screen_progressive(
                clock,
                scorer,
                &config.training_data,
                &incumbent.creature,
                candidates,
                ProgressiveConfig {
                    ladder,
                    threshold: config.screen_threshold,
                    batch: batch_idx,
                    remaining_after: sweep.remaining(),
                    workspace,
                },
            ) {
                Ok(screen) => {
                    consecutive_fail = 0;
                    // The incumbent is scored alongside every stage, and a
                    // stage below the promotion rate is a fraction of a
                    // promotion-rate creature-score (#104).
                    cost.observe_screen(screen.screen_ms, screen.promotion_rate_creatures(ladder));
                    log::detail(&format!(
                        "screen: {} winners / {} losers in {}ms",
                        screen.winners.len(),
                        screen.losers.len(),
                        screen.screen_ms
                    ));
                    journal::append(
                        &journal_path,
                        &Event::Screen {
                            winners: screen.winners.len(),
                            losers: screen.losers.len(),
                            ms: screen.screen_ms,
                        },
                    )?;
                    // The control is fully described by `screen` above; a
                    // ladder is not, so each rung says what it cost and
                    // what it ended (#104).
                    if ladder.is_progressive() {
                        log::detail(&screen_ladder_line(&screen, batch_size));
                        for stage in &screen.stages {
                            journal::append(
                                &journal_path,
                                &Event::ScreenStage {
                                    batch: batch_idx,
                                    stage: stage.stage,
                                    rate: stage.rate,
                                    phase: stage.phase,
                                    entered: stage.entered,
                                    rejected: stage.rejected,
                                    promoted: stage.promoted,
                                    records_scored: stage.records_scored,
                                    mean_delta: stage.mean_delta,
                                    ms: stage.ms,
                                    outcome: stage.outcome.to_string(),
                                },
                            )?;
                        }
                    }
                    for w in screen.winners.iter().filter(|w| !w.candidate.is_group()) {
                        funnel.record_sample_winner(crate::throughput::VisitKind::of_visit(
                            &w.candidate.uuid,
                        ));
                    }
                    let mut coverage = visits.clone();
                    // A sampled winner is a lead, and only full scoring
                    // settles it. In a coverage tail nothing will score it,
                    // so filing it as checked would bury it: the record is
                    // the freshest in the store, `oldest_screened_first`
                    // sorts it last, and unchecked-first would defer it
                    // behind every never-screened neuron on the creature.
                    // It stays unchecked, so the next run screens *and*
                    // scores it (Issue #91).
                    // A group candidate files no screen record for the
                    // neuron it was keyed on (Issue #108): what was screened
                    // is the neighbourhood, and marking a member checked
                    // would claim coverage of a single cut nothing tried.
                    if !coverage_tail {
                        for w in screen.winners.iter().filter(|w| !w.candidate.is_group()) {
                            coverage.push(ScreenTry::scored(
                                w.candidate.uuid.as_str(),
                                w.candidate.kind,
                                ScreenOutcomeKind::Winner,
                            ));
                        }
                    }
                    for l in screen
                        .losers
                        .iter()
                        .filter(|l| l.kind != crate::sweep::CandidateKind::Group)
                    {
                        coverage.push(ScreenTry::scored(
                            l.uuid.as_str(),
                            l.kind,
                            ScreenOutcomeKind::Loser,
                        ));
                    }
                    file_batch_screens(
                        store,
                        &mut screens,
                        &mut progress,
                        &coverage,
                        &journal_path,
                        batch_idx,
                        scan_block_records,
                    )?;
                    if let Some(log) = &candidate_log {
                        // A group loser's delta belongs to the whole
                        // neighbourhood, so it is not a row about the
                        // neuron it was keyed on (#108) — the same rule the
                        // judged rows, the bundle pool and screen coverage
                        // already follow.
                        let solo: Vec<crate::sweep::ScreenedLoser> = screen
                            .losers
                            .iter()
                            .filter(|l| l.kind != crate::sweep::CandidateKind::Group)
                            .cloned()
                            .collect();
                        log.screened_out(
                            &incumbent.creature,
                            &activation,
                            &incumbent.checksum,
                            &solo,
                            screen.screen_ms,
                            // Winners, losers and the incumbent: every
                            // creature the one screen call scored.
                            screen.winners.len() + screen.losers.len() + 1,
                        );
                    }
                    screen.winners
                }
                Err(e) => {
                    consecutive_fail += 1;
                    log::warn(&format!("screen failed: {e}"));
                    // The scorer lost the candidates, not the visits the
                    // sweep already made past them (#93) — filed before the
                    // failure limit is consulted, so the last batch's
                    // coverage is not thrown away with the run. A batch with
                    // nothing to file journals nothing: an empty screened
                    // record would claim coverage work that never happened.
                    if !visits.is_empty() {
                        file_batch_screens(
                            store,
                            &mut screens,
                            &mut progress,
                            &visits,
                            &journal_path,
                            batch_idx,
                            scan_block_records,
                        )?;
                    }
                    if consecutive_fail >= config.max_consecutive_scorer_failures {
                        stop_reason = "scorer-failures".into();
                        break;
                    }
                    batch_idx += 1;
                    experiments += 1;
                    continue;
                }
            }
        } else {
            // Screening off: every candidate goes straight to full scoring,
            // so every candidate is checked and must leave a screen record.
            let mut coverage = visits.clone();
            coverage.extend(
                candidates
                    .iter()
                    .filter(|c| !c.is_group())
                    .map(|c| ScreenTry::scored(c.uuid.as_str(), c.kind, ScreenOutcomeKind::Winner)),
            );
            file_batch_screens(
                store,
                &mut screens,
                &mut progress,
                &coverage,
                &journal_path,
                batch_idx,
                scan_block_records,
            )?;
            candidates
                .into_iter()
                .map(|c| SampledWinner {
                    delta: 1.0,
                    score: 1.0,
                    baseline_score: 0.0,
                    candidate: c,
                })
                .collect()
        };

        experiments += 1;
        batch_idx += 1;
        if !scan_batch {
            screened_batches += 1;
        }
        if coverage_tail {
            // The losers and the visits the razor could propose nothing for are
            // filed: those are finished business. The winners are not — nothing
            // in this run will score them — so they are left unchecked for the
            // next run to screen and full-score.
            tail_batches += 1;
            tail_screened += batch_size;
            if !sampled.is_empty() {
                log::detail(&format!(
                    "coverage: {} sampled winner(s) left unchecked for the next run to score",
                    sampled.len()
                ));
            }
            continue;
        }
        if sampled.is_empty() {
            log::detail("no sampled winners; continuing sweep");
            continue;
        }
        tally.screened += sampled.len();

        // Every screened winner is full-scored: `--max-full` caps how many are
        // scored *individually* and never which combinations are tried
        // (Issue #54). Confirmed winners from earlier batches join for bundle
        // membership only — they already have a verdict (Issue #56).
        pool = standing_pool(&pool, &incumbent.creature, &activation, &merges);
        log::detail(&full_scoring_line(
            config.max_full,
            sampled.len(),
            pool.len(),
        ));

        let remaining = deadline.saturating_duration_since(clock.now());
        let max_entries = match cost.cohort_budget(remaining) {
            CohortBudget::Unmeasured => None,
            CohortBudget::Entries(n) => Some(n),
            CohortBudget::TooSmall => {
                // Starting a cohort that cannot finish overruns the deadline,
                // and GRQ runs Ockham on a schedule. The winners are already
                // in the screen cache, so the next run picks them up.
                log::warn(&format!(
                    "full: {}s left, est {:.0}ms/creature — too small for a cohort; stopping",
                    remaining.as_secs(),
                    cost.per_creature_ms().unwrap_or(0.0)
                ));
                stop_reason = "budget".into();
                break;
            }
        };
        match evaluate_full(
            clock,
            scorer,
            &config.training_data,
            &incumbent.creature,
            &activation,
            &sampled,
            FullConfig {
                min_improvement: config.min_improvement,
                dir: &workspace.join(format!("full-{batch_idx}")),
                best_path: Some(&config.output_dir.join("best.json")),
                extra_plans: &[],
                group_plans: &[],
                max_individuals: config.max_full,
                pool: &pool,
                max_entries,
                merges: &merges,
            },
        ) {
            Ok(full) => {
                consecutive_fail = 0;
                cost.observe_full(full.full_ms, full.entries());
                if let Some(ms) = full.confirm_ms {
                    cost.observe_confirm(ms);
                }
                log::detail(&format!(
                    "full: {} individuals, {} bundles, {} skipped, {}ms, accepted={}",
                    full.individuals.len(),
                    full.bundles.len(),
                    full.skipped_bundles,
                    full.full_ms,
                    full.winner.is_some()
                ));
                if full.dropped() > 0 {
                    log::detail(&budget_trim_line(
                        remaining,
                        cost.per_creature_ms().unwrap_or(0.0),
                        &full,
                    ));
                }
                if full.capped_plans > 0 {
                    log::detail(&format!(
                        "bundles: {} plan(s) beyond the cap of {} were not built",
                        full.capped_plans,
                        crate::promote::MAX_BUNDLE_PLANS
                    ));
                }
                journal_full(&journal_path, &full, clock, started)?;
                journal::append(
                    &journal_path,
                    &Event::Budget {
                        est_ms_per_creature: cost.per_creature_ms().unwrap_or(0.0),
                        remaining_secs: remaining.as_secs(),
                        entries: full.entries(),
                        dropped_individuals: full.dropped_individuals,
                        dropped_bundles: full.dropped_bundles,
                    },
                )?;
                tally.observe(&full, config.min_improvement);
                // The scored, confirmed and applied end of the funnel (#162).
                funnel.observe_full(&full, config.min_improvement);
                // Calibration (Issue #321): every scan-proposed individual is
                // compared against the prediction that proposed it, and the row
                // is filed beside the run's coverage report. A gap beyond
                // `CALIBRATION_WARN_GAP` is a bug to fix, not a tolerance to
                // widen, so it is warned about loudly.
                if let Some(scan) = scan_index.as_ref() {
                    for cand in &full.individuals {
                        if cand.uuids.len() != 1 {
                            continue;
                        }
                        let uuid = &cand.uuids[0];
                        let Some(pred) = scan.prediction(uuid) else {
                            continue;
                        };
                        let gap = (pred.delta_score - cand.delta).abs();
                        scan_calibration.push(serde_json::json!({
                            "uuid": uuid,
                            "model": pred.model,
                            "predictedDeltaScore": pred.delta_score,
                            "predictedDeltaError": pred.delta_error,
                            "scoredDelta": cand.delta,
                            "gap": gap,
                        }));
                        if gap > crate::scan::CALIBRATION_WARN_GAP {
                            log::warn(&format!(
                                "scan calibration: predicted Δ {:.3e} vs scored Δ {:.3e} for \
                                 {uuid} (gap {:.3e}) — investigate before widening any tolerance",
                                pred.delta_score, cand.delta, gap
                            ));
                        }
                    }
                }
                if let Some(log) = &candidate_log {
                    log.judged(
                        &incumbent.creature,
                        &activation,
                        &incumbent.checksum,
                        &sampled,
                        &full,
                    );
                }
                file_full_outcome(store, &mut known, &sampled, &full, scan_block_records);
                update_pool(&mut pool, &sampled, &full, config.min_improvement);
                if let Some(win) = full.winner {
                    last_accept = Some(apply_local_win(
                        config,
                        corpus,
                        workspace,
                        &mut meta,
                        &mut incumbent,
                        &mut activation,
                        &mut merges,
                        &mut accepts,
                        experiments,
                        opening_score,
                        &mut current_score,
                        win,
                        "search",
                        store.map(|_| screens.as_slice()),
                        opening_hidden,
                    )?);
                    restart_after_accept(
                        &incumbent,
                        &activation,
                        &merges,
                        seed,
                        ordering,
                        unchecked_first,
                        &screens,
                        &prior,
                        &lifetime_last_seen,
                        &run_visited,
                        &mut sweep,
                        &mut pool,
                        &mut pass_candidates,
                    );
                    // The neighbourhoods this run screened were judged against
                    // an incumbent that no longer exists, so they are offered
                    // again on the new one (Issue #108).
                    tried_groups.clear();
                    log::detail(&format!(
                        "restarted sweep after accept; {} hidden remaining; {} confirmed winner(s) still standing",
                        incumbent.hidden_neurons(),
                        pool.len()
                    ));
                }
            }
            Err(e) => {
                consecutive_fail += 1;
                log::warn(&format!("full score failed: {e}"));
                if consecutive_fail >= config.max_consecutive_scorer_failures {
                    stop_reason = "scorer-failures".into();
                    break;
                }
            }
        }
    }

    if coverage_tail {
        // A fault ends the tail *and* the run, so it names both; anything else
        // filled `tail_end` on its way out.
        let ended = if tail_end.is_empty() {
            stop_reason.clone()
        } else {
            tail_end
        };
        log::info(&format!(
            "coverage tail: {tail_batches} batch(es), {tail_screened} candidate(s) screened after \
             the accept; {} newly checked this run; ended {ended} (#91)",
            progress.count()
        ));
        journal::append(
            &journal_path,
            &Event::CoverageTail {
                batches: tail_batches,
                screened: tail_screened,
                newly_checked: progress.count(),
                ended,
            },
        )?;
    }

    // What the run tried, kept and rejected, for the commit description and
    // `--report` (Issue #59). Journalled whenever anything was screened, so a
    // run with no learnings dir still reports its economics.
    let winners = tally.finish(pool.len(), cost.per_creature_ms());
    if winners.has_any() {
        log::info(&winners.summary());
        journal::append(
            &journal_path,
            &Event::Winners {
                screened: winners.screened,
                confirmed: winners.confirmed,
                applied: winners.applied,
                carried: winners.carried,
                plans: winners.plans,
                skipped: winners.skipped,
                best_cuts: winners.best_cuts,
                best_delta: winners.best_delta,
                dropped: winners.dropped,
                est_ms_per_creature: winners.est_ms_per_creature,
            },
        )?;
    }

    // How far the run itself moved the fleet (Issue #77). Computed with or
    // without a store: coverage state is only *reportable* with one, but a run
    // that advanced nothing must say so either way.
    let tagged: HashSet<String> = meta.neuron_tags.keys().cloned().collect();
    let cov = crate::coverage::coverage(
        &incumbent.creature,
        &tagged,
        &screens,
        opening_hidden.saturating_sub(incumbent.hidden_neurons()),
    );
    let newly_screened = progress.count();
    if let Some(warning) = crate::coverage::zero_progress_warning(newly_screened, cov.unchecked()) {
        log::warn(&warning);
    }

    // An accept publishes `best.json` the moment it lands, so the `sweep X/Y`
    // in its check-in subject is the figure at the cut — and the run keeps
    // screening afterwards, whether in a coverage tail (#91) or in the rebuilt
    // sweep a search accept restarts. Re-stamp the subject from the same final
    // snapshot the commit description is written from, or the two disagree:
    // one GRQ-sampler commit reported 10338/55649 in its subject and
    // 13481/55649 in its body (#171). Only the tag changes: the creature
    // published is the one the accept produced, which is the creature the
    // snapshot was measured over.
    //
    // Guarded on the screen store because that is the only thing the re-stamp
    // can change: without one there is no coverage to carry, so the tag the
    // accept wrote is already the tag the run finishes on, and re-publishing
    // `best.json` to say nothing new would be a write that claims work it did
    // not do.
    if store.is_some()
        && let Some(stamp) = &last_accept
    {
        meta.stamp_acceptance(&OckhamProgress {
            accepts: stamp.accepts,
            experiments: stamp.experiments,
            opening: opening_score,
            score: stamp.score,
            error: stamp.error,
            last: stamp.last,
            origin: stamp.origin,
            cuts: stamp.cuts,
            coverage: store.map(|_| cov),
            epoch: store.map(|_| corpus.identity.as_str()),
        });
        publish_best(config, &meta, &incumbent.creature, &stamp.checksum)?;
        log::detail("coverage: re-stamped the check-in tag from the run's final snapshot");
    }

    // Coverage is only meaningful with the screen store behind it; without one
    // there is no coverage state to report, so nothing is journalled.
    if store.is_some() {
        // How many times the razor has been round the creature (Issue #140).
        // Re-read rather than counted forward from the open: several hosts sweep
        // the same creature at once, so the markers filed while this run worked
        // are part of the epoch's total, and a marker this run failed to write
        // must not be reported as though it had landed. The store is the figure
        // the next run will read back, so it is the figure published here.
        let completed_epoch = store
            .and_then(|s| match s.load_passes() {
                Ok(markers) => Some(crate::learnings::epoch_passes(&markers, &corpus.identity)),
                Err(e) => {
                    log::warn(&format!(
                        "pass markers unreadable ({e}); reporting the count this run knows of"
                    ));
                    None
                }
            })
            .unwrap_or(epoch_passes_at_open + passes_filed);
        let mut passes = crate::coverage::Passes::measured(
            restarts,
            completed_epoch,
            progress.visit_counts(),
            progress.revisit_counts(),
            cov.checkable,
        );
        // Where the attempts were first reached, when a store was read (#317).
        passes.origins = progress.origins();
        // Rates over the run's **measured** wall clock (Issue #162), never the
        // configured timeout: a run that stopped on its experiment cap, lost a
        // cohort to the deadline or spent most of its budget in replay still
        // reports the throughput it actually achieved.
        let throughput = crate::throughput::Throughput::measured(
            funnel,
            progress.visit_counts(),
            progress.revisit_counts(),
            clock.ms_since(started),
            cov.hidden,
            cov.synapses,
        );
        // The epoch travels with the figure, so a log read months later can
        // tell a fresh epoch from a collapse in coverage (Issue #102).
        log::info(&format!(
            "{} · epoch corpus {} · pass {} ({} strict complete; {:.2} equivalent this run)",
            cov.summary(),
            crate::coverage::short_epoch(&corpus.identity),
            passes.current_pass,
            passes.sweeps_completed_epoch,
            passes.equivalent_passes_run
        ));
        journal::append(
            &journal_path,
            &Event::Coverage {
                hidden: cov.hidden,
                tagged: cov.tagged,
                checkable: cov.checkable,
                checked: cov.checked,
                synapses: cov.synapses,
                synapses_checked: cov.synapses_checked,
                blocked: cov.blocked,
                blocked_by_reason: cov.blocked_by_reason,
                cut: cov.cut,
                corpus_identity: Some(corpus.identity.clone()),
                passes: Some(Box::new(passes)),
                throughput: Some(Box::new(throughput)),
            },
        )?;
        // The GRQ-facing commit-description artefacts (Issues #40, #59). A
        // write fault warns rather than failing the run, matching the learnings
        // cache: coverage is reporting, and reporting must never lose pruning.
        // The records this run filed are history too, and its own epoch must
        // appear in its own history line (Issue #102) and in its lifetime
        // figures (Issue #317).
        screen_history.merge(&screens);
        let report = crate::coverage::CoverageReport {
            coverage: cov,
            newly_screened,
            winners: winners.has_any().then_some(winners),
            corpus_identity: Some(corpus.identity.clone()),
            history: Some(screen_history.over(&incumbent.creature))
                .filter(crate::coverage::History::has_any),
            passes: Some(passes),
            throughput: Some(throughput),
            // Lifetime coverage across every epoch, or why it is unavailable
            // (Issue #317). Reporting only: nothing here reorders the sweep.
            lifetime: Some(screen_history.lifetime(&incumbent.creature, &corpus.identity)),
            // The ordering the sweep was actually built with (Issue #317).
            ordering: Some(crate::coverage::OrderingReport {
                strategy: ordering.effective_strategy().name().to_string(),
                seed,
                unchecked_first,
            }),
            // The one snapshot every final figure is rendered from (#171):
            // `cov`, measured above over the creature the run finished on, and
            // the same value the re-stamped check-in subject carries.
            snapshot: Some(crate::coverage::Snapshot::final_over(
                incumbent.checksum.clone(),
            )),
        };
        match crate::coverage::write_files(&config.output_dir, &report, config.candidates) {
            Ok(()) => log::detail(&format!(
                "coverage: wrote {} and {}",
                crate::coverage::COVERAGE_TEXT_FILE,
                crate::coverage::COVERAGE_JSON_FILE
            )),
            Err(e) => log::warn(&format!("coverage files not written: {e}")),
        }
        // The predicted-vs-scored rows this run produced (Issue #321): one
        // JSON object per line, so the calibration audit grows append-only
        // beside the coverage report. Never a tolerance: a gap beyond
        // `CALIBRATION_WARN_GAP` was already warned about when it was seen.
        if !scan_calibration.is_empty() {
            let path = config.output_dir.join("scan-calibration.jsonl");
            let mut text = scan_calibration
                .iter()
                .map(|row| serde_json::to_string(row).unwrap_or_else(|_| "{}".into()))
                .collect::<Vec<_>>()
                .join("\n");
            text.push('\n');
            if let Err(e) = std::fs::write(&path, text) {
                log::warn(&format!("{}: {e}", path.display()));
            } else {
                log::detail(&format!(
                    "scan: wrote {} calibration row(s) to {}",
                    scan_calibration.len(),
                    path.display()
                ));
            }
        }
    }

    journal::append(
        &journal_path,
        &Event::Stop {
            reason: stop_reason.clone(),
            accepts,
            experiments,
            final_score: current_score,
            cumulative_delta: current_score - opening_score,
            final_hidden: incumbent.hidden_neurons(),
            final_synapses: incumbent.creature.synapses.len(),
            elapsed_ms: clock.ms_since(started),
            newly_screened,
        },
    )?;
    log::info(&format!(
        "stop reason={stop_reason}  accepts={accepts}  experiments={experiments}  \
         newlyScreened={newly_screened}  restarts={restarts}  Δ={:.3e}",
        current_score - opening_score
    ));

    Ok(LoopOut {
        activation,
        seed,
        accepts,
        experiments,
        stop_reason,
        newly_screened,
        cumulative_delta: current_score - opening_score,
    })
}

/// Turn the run over to screening after a replay accept, or refuse when nothing
/// is owed.
///
/// A replayed known win used to end the run then and there, so the prune could
/// check in. It also ended the run's *other* job: nine consecutive GRQ-sampler
/// check-ins reported `progress: 0 newly screened this run` while the razor
/// kept cutting, because every one of those runs accepted before it screened
/// anything (Issue #91).
///
/// The replay accept still ends the search — `best.json` is already written,
/// and nothing after this replays, full-scores or accepts — but the budget it
/// leaves behind goes to coverage, one screening batch after another, so a run
/// that accepts early still checks in with the ~100-per-batch the fleet
/// expects. The sweep is rebuilt over the creature the accept just changed,
/// which re-applies unchecked-first selection (#38) against the records filed
/// so far. A *search* accept never comes here: since Issue #96 removed the
/// accept cap it restarts the sweep and keeps searching, so a run stops only
/// on its budget.
///
/// Returns `false` — stop now, as before — when there is nothing left to
/// screen: no hidden neurons, no budget, no screen store to file the coverage
/// in, or no sampled screen to check them with. With `--screen-sample-rate 0`
/// the only check available is a full-corpus cohort, and that is precisely the
/// search this accept ended; with no store there is no coverage to advance,
/// because the records would not outlive the run.
#[allow(clippy::too_many_arguments)]
fn open_coverage_tail(
    incumbent: &Incumbent,
    activation: &ActivationStats,
    merges: &MergeIndex,
    seed: u64,
    ordering: crate::ordering::OrderingConfig<'_>,
    unchecked_first: bool,
    screens: &[Screened],
    prior: &PriorHint<'_>,
    last_seen: &HashMap<String, u64>,
    run_visited: &HashSet<String>,
    clock: &dyn Clock,
    deadline: Instant,
    has_store: bool,
    has_screen: bool,
    reason: &str,
    sweep: &mut Sweep,
    pool: &mut Vec<BundleMember>,
    pass_candidates: &mut usize,
) -> bool {
    let remaining = deadline.saturating_duration_since(clock.now());
    if !incumbent.has_visits() || remaining.is_zero() || !has_store || !has_screen {
        return false;
    }
    restart_after_accept(
        incumbent,
        activation,
        merges,
        seed,
        ordering,
        unchecked_first,
        screens,
        prior,
        last_seen,
        run_visited,
        sweep,
        pool,
        pass_candidates,
    );
    log::info(&format!(
        "{reason}: the search is over; spending the remaining {}s screening for coverage (#91)",
        remaining.as_secs()
    ));
    true
}

/// Rebuild the sweep and the carried pool against the creature an accept moved.
///
/// The one place a post-accept restart happens, so the search restart and the
/// coverage tail cannot drift apart: both must re-apply unchecked-first
/// selection to the *new* creature, and both must drop pool members the accept
/// removed — those were measured against an incumbent that has moved, so they
/// are candidates to re-try, never facts to re-apply.
#[allow(clippy::too_many_arguments)]
fn restart_after_accept(
    incumbent: &Incumbent,
    activation: &ActivationStats,
    merges: &MergeIndex,
    seed: u64,
    ordering: crate::ordering::OrderingConfig<'_>,
    unchecked_first: bool,
    screens: &[Screened],
    prior: &PriorHint<'_>,
    last_seen: &HashMap<String, u64>,
    run_visited: &HashSet<String>,
    sweep: &mut Sweep,
    pool: &mut Vec<BundleMember>,
    pass_candidates: &mut usize,
) {
    *sweep = fresh_sweep(
        &incumbent.creature,
        activation,
        seed,
        ordering,
        unchecked_first,
        screens,
        prior,
        last_seen,
        run_visited,
    );
    *pass_candidates = 0;
    *pool = standing_pool(pool, &incumbent.creature, activation, merges);
}

/// Build a sweep over the current incumbent, unchecked-first when enabled.
///
/// The one place a sweep is created (Issue #77): the opening sweep, the
/// post-accept restart and the exhausted-sweep restart must all order the
/// permutation the same way, or a restart would silently drop the
/// coverage-driven selection the run started with.
///
/// The seed is passed through unchanged on every restart (Issue #316), so a
/// restart never reorders the survivors. With unchecked-first on, in-run
/// coverage still advances because `screens` grows and block B holds what this
/// run screened; with it off, `defer_visited` moves what this run already
/// reached (`run_visited`) behind the unvisited ones. `last_seen` is the
/// lifetime screen time per visit, scheduling evidence for the age stream only.
#[allow(clippy::too_many_arguments)]
fn fresh_sweep(
    creature: &CreatureExport,
    activation: &ActivationStats,
    seed: u64,
    ordering: crate::ordering::OrderingConfig<'_>,
    unchecked_first: bool,
    screens: &[Screened],
    prior: &PriorHint<'_>,
    last_seen: &HashMap<String, u64>,
    run_visited: &HashSet<String>,
) -> Sweep {
    // The seeded pool holds every synapse visit (#135) and the run now walks
    // them: a pure edge cut is screened, scored and accepted exactly as a
    // neuron cut is (Issue #138), so nothing is dropped here and
    // `Event::Start` reports no deferral.
    let mut sweep = Sweep::with_ordering(creature, activation, seed, ordering);
    // Old-corpus wins go first, so they lead the priority stream that
    // `prefer_unchecked` alternates with its age stream: they get at most every
    // other slot of the unchecked block rather than the absolute front, and an
    // unchecked old win still leads it (Issue #316).
    prefer_prior_corpus(&mut sweep, prior, screens, creature);
    if unchecked_first {
        prefer_unchecked(&mut sweep, screens, creature, last_seen);
    } else {
        // Without unchecked-first nothing else bounds the priority prefix, so
        // take turns with corpus-seeded exploration here (Issue #316); then
        // what this run already reached goes behind the unvisited rest.
        sweep.prefer_exploration(last_seen);
        sweep.defer_visited(run_visited);
    }
    sweep
}

/// Old-corpus verdicts, and what turns them into a priority queue (Issue #88).
///
/// Held by reference and rebuilt into a uuid list on every sweep, because the
/// list depends on the creature: an accept removes neurons, and a hint for a
/// uuid that is no longer there is not a hint.
struct PriorHint<'a> {
    /// Whether `--old-corpus-first` is in force for this run.
    ///
    /// Separate from an empty `records`, so a run with the priority **on** and
    /// nothing to prioritise still says `0` rather than saying nothing at all.
    enabled: bool,
    /// Verdicts loaded from sibling `corpus-*` directories, never from this one,
    /// each stamped with the epoch that established it (#101).
    records: &'a [HistoricalLearning],
    /// This run's corpus: a uuid already screened under it needs no priority.
    corpus_identity: &'a str,
    /// Measured delta above which an unapplied old win still counts as one.
    min_improvement: f64,
}

impl PriorHint<'_> {
    /// The hint switched off — the flag disabled, or no cache to read.
    fn none() -> Self {
        Self {
            enabled: false,
            records: &[],
            corpus_identity: "",
            min_improvement: 0.0,
        }
    }
}

/// Move old-corpus wins to the front of the sweep's unvisited tail (Issue #88).
///
/// Run **before** the unchecked-first reorder (Issue #316): the wins then lead
/// the priority stream that reorder alternates with its age stream, so they get
/// at most every other slot of the unchecked block rather than the absolute
/// front, and cannot starve never-visited or long-unvisited visits.
///
/// A hidden neuron the fleet removed under earlier training data, still on the
/// incumbent and unchecked under this corpus, is the likeliest thing on the
/// creature to be removable again — so it is looked at before neurons with no
/// history at all. Selection only: [`Sweep::prefer`] reorders the same UUIDs,
/// every one of them still faces the sample screen and full-corpus scoring, and
/// nothing here changes how coverage is counted.
///
/// The count logged and recorded is what `prefer` actually **moved**, not what
/// the hint asked for: a uuid the sweep no longer holds was not prioritised.
fn prefer_prior_corpus(
    sweep: &mut Sweep,
    prior: &PriorHint<'_>,
    screens: &[Screened],
    creature: &CreatureExport,
) {
    if !prior.enabled {
        return;
    }
    let priority = prior_corpus_priority(
        prior.records,
        screens,
        creature,
        prior.corpus_identity,
        prior.min_improvement,
    );
    sweep.old_corpus_first = sweep.prefer(&priority);
    log::info(&format!(
        "coverage: {} neuron(s) prioritised from older corpus caches (#88)",
        sweep.old_corpus_first
    ));
}

/// The screen record one sweep skip files (Issues #93, #103).
///
/// A standing full-corpus verdict is the strongest check there is — the cut was
/// proposed, scored and judged — so it is filed as a known failure and carries
/// no blocked reason. Everything else is filed as a blocked visit.
///
/// The known-failure claim is made only for the skip that actually carries
/// [`crate::sweep::KNOWN_FAILURE_REASON`], never as a default: `SweepSkip` has
/// public fields, and a skip that named no reason code would otherwise be
/// upgraded to "the fleet scored and judged this cut" — a claim nothing made.
/// A skip with neither is blocked for an explicit-but-unknown reason, which is
/// what [`crate::blocked::BlockedReason::Other`] is for.
fn skip_try(skip: &crate::sweep::SweepSkip) -> ScreenTry<'_> {
    if skip.reason == crate::sweep::KNOWN_FAILURE_REASON && skip.blocked.is_none() {
        return ScreenTry::visited(&skip.uuid, crate::learnings::SCREEN_KIND_KNOWN_FAILURE);
    }
    ScreenTry::blocked(
        &skip.uuid,
        skip.blocked.unwrap_or(crate::blocked::BlockedReason::Other),
    )
}

/// `other: 41, known-failure: 3` — one batch's skips, by reason.
///
/// The kind filed against a skipped visit is only two buckets wide, so the
/// reason itself would otherwise be discarded: an unexpected skip — a
/// non-finite mean, a candidate that failed `creature.validate()` — would be
/// indistinguishable in the audit trail from the aggregate structure that
/// accounts for most of them, and a neuron the razor could prune on a later
/// pass would be silently filed alongside one it never can (Issue #93).
///
/// Counted by [`crate::blocked::BlockedReason`] code since #103, so the line
/// here, the record on disk and the coverage breakdown are the same categories
/// — the old word-prefix classifier could not be reconciled with either.
/// Commonest first, so the head of the line answers "why is this creature not
/// being pruned?".
fn skip_reason_tally(skips: &[crate::sweep::SweepSkip]) -> String {
    let mut counts: Vec<(&str, usize)> = Vec::new();
    for skip in skips {
        let class = skip
            .blocked
            .map(crate::blocked::BlockedReason::code)
            .unwrap_or(crate::sweep::KNOWN_FAILURE_REASON);
        match counts.iter_mut().find(|(seen, _)| *seen == class) {
            Some((_, n)) => *n += 1,
            None => counts.push((class, 1)),
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    counts
        .iter()
        .map(|(class, n)| format!("{class}: {n}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Reorder the sweep's unvisited tail unchecked-first, stalest-first (Issue #38).
///
/// Selection only: nothing here removes a neuron from the sweep, so a run that
/// runs out of never-screened neurons recycles the stalest ones instead of
/// stopping. With no screen records the unchecked block still alternates the
/// strategy order with the age stream (Issue #316); `last_seen` is lifetime
/// scheduling evidence, never current-epoch coverage.
fn prefer_unchecked(
    sweep: &mut Sweep,
    screens: &[Screened],
    creature: &CreatureExport,
    last_seen: &HashMap<String, u64>,
) {
    let screened = screened_uuids(screens, creature);
    let oldest = oldest_screened_first(screens, creature);
    let deferred = sweep.order[sweep.next..]
        .iter()
        .filter(|uuid| screened.contains(*uuid))
        .count();
    let unchecked = sweep.remaining() - deferred;
    sweep.prefer_unchecked(&screened, &oldest, last_seen);
    log::info(&format!(
        "coverage: {unchecked} unchecked first, {deferred} already screened deferred"
    ));
}

fn journal_full(
    path: &std::path::Path,
    full: &FullOutcome,
    clock: &dyn Clock,
    started: Instant,
) -> Result<(), String> {
    journal::append(
        path,
        &Event::Full {
            individuals: full.individuals.len(),
            bundles: full.bundles.len(),
            groups: full.groups.len(),
            accepted: full.winner.is_some(),
            score: full.winner.as_ref().map(|w| w.candidate.score),
            delta: full.winner.as_ref().map(|w| w.candidate.delta),
            cuts: full.winner.as_ref().map_or(0, |w| w.candidate.uuids.len()),
            elapsed_ms: clock.ms_since(started),
        },
    )
}

/// Run the exact feasibility scan for the current incumbent (Issue #321),
/// once per creature: load the scan cache when it matches, compute it
/// otherwise, journal the outcome, file the `estimated` coverage records and
/// hand back the proposal queue plus the covered-visit set.
///
/// Any scan failure fails the run — unsupported structure is a clear error,
/// never a fallback to an estimate. The scan's own baseline error is checked
/// against the scorer's authoritative one: a large gap means the two forward
/// passes disagree, which is exactly what the calibration criterion exists to
/// catch.
///
/// `scored_error` and `scored_penalty` are the scorer's figures for `incumbent`
/// itself. After an accept they are the accepted candidate's, not the opening
/// baseline's.
/// A feasibility scan's index, covered visits and elapsed milliseconds.
type ScannedFeasibility = (crate::scan::ScanIndex, HashSet<String>, u64);

#[allow(clippy::too_many_arguments)]
fn run_feasibility_scan(
    config: &OckhamConfig,
    clock: &dyn Clock,
    incumbent: &Incumbent,
    activation: &ActivationStats,
    merges: &MergeIndex,
    corpus: &crate::corpus::CorpusInfo,
    scored_error: f64,
    scored_penalty: f64,
    cost_name: Option<&str>,
    known: &[crate::learnings::Learning],
    store: Option<&LearningsStore>,
    screens: &mut Vec<Screened>,
    progress: &mut crate::coverage::ScreenProgress,
    funnel: &mut crate::throughput::Funnel,
    journal_path: &std::path::Path,
    workspace: &std::path::Path,
    cancel: &CancelToken,
    deadline: Instant,
) -> Result<Result<ScannedFeasibility, &'static str>, String> {
    // Back-test rows: previously full-scored single-synapse cuts, the recorded
    // scorer Δ the issue's acceptance criterion replays the prediction against.
    let back_test_rows: Vec<(String, f64, bool)> = known
        .iter()
        .filter(|l| l.kind == "synapse")
        .filter_map(|l| {
            l.full_delta
                .map(|d| (l.uuid.clone(), d, l.outcome == Outcome::Accepted))
        })
        .collect();

    let cache = crate::scan::cache_path(
        workspace,
        &incumbent.checksum,
        &corpus.identity,
        &activation.sample.tag(),
    );
    let (outcome, from_cache) = if let Some(cached) = crate::scan::load_cached_scan(
        &cache,
        &incumbent.checksum,
        &corpus.identity,
        &activation.sample.tag(),
        cost_name,
        scored_penalty,
    )? {
        log::detail(&format!(
            "scan: cached predictions for {} ({} predictions, {} unmodeled)",
            incumbent.short_checksum(),
            cached.predictions.len(),
            cached.unmodeled.len()
        ));
        (cached, true)
    } else {
        let computed = match crate::scan::scan_feasibility(
            clock,
            &incumbent.creature,
            &incumbent.checksum,
            activation,
            merges,
            &config.training_data,
            corpus,
            scored_error,
            scored_penalty,
            cost_name,
            config.scan_block_records,
            &back_test_rows,
            cancel,
            Some(deadline),
        ) {
            Ok(computed) => computed,
            // A cancel or the run deadline mid-scan is a graceful stop, not a
            // failed run: the caller ends the loop with that stop reason, as it
            // does for the same stops between experiments (Issue #321).
            Err(crate::scan::ScanError::Cancelled) => return Ok(Err("cancelled")),
            Err(crate::scan::ScanError::Deadline) => return Ok(Err("timeout")),
            Err(e) => return Err(e.to_string()),
        };
        if let Err(e) = crate::scan::store_cached_scan(&cache, &computed) {
            log::warn(&format!("scan cache not written: {e}"));
        }
        (computed, false)
    };
    let scan_ms = outcome.ms;

    // The scan's own forward pass must read the same error the scorer
    // reported, to the same f32 accumulation noise as every cut: a gap beyond
    // `CALIBRATION_WARN_GAP` is warned about as a bug, never a wider tolerance.
    let gap = (outcome.baseline_error - scored_error).abs();
    if gap > crate::scan::CALIBRATION_WARN_GAP {
        log::warn(&format!(
            "scan: baseline error gap {gap:.3e} (scan {} vs scorer {}) — the scan's forward \
             pass disagrees with the scorer",
            outcome.baseline_error, scored_error
        ));
    } else {
        log::detail(&format!("scan: baseline error gap {gap:.3e}"));
    }

    let promising = outcome
        .predictions
        .iter()
        .filter(|p| p.delta_score >= config.min_improvement)
        .count();
    log::info(&format!(
        "scan: {} predictions, {} unmodeled, {promising} promising (>= {}) over {} records in \
         {}ms; growth cost {:.3e}",
        outcome.predictions.len(),
        outcome.unmodeled.len(),
        config.min_improvement,
        outcome.record_count,
        outcome.ms,
        outcome.growth_cost
    ));
    log::detail(&format!(
        "scan: back-test {} rows / {} matched, mean gap {:.3e}, max gap {:.3e}, AUC {:.3}",
        outcome.back_test.rows,
        outcome.back_test.matched,
        outcome.back_test.mean_abs_gap,
        outcome.back_test.max_abs_gap,
        outcome.back_test.auc
    ));

    // Coverage: every scanned visit is checked, under the distinct
    // `estimated` state, and counted on the scan stage of the funnel.
    let tries: Vec<ScreenTry<'_>> = outcome
        .predictions
        .iter()
        .filter(|p| !progress.seen(&p.uuid))
        .map(|p| ScreenTry::estimated(&p.uuid))
        .collect();
    let before = screens.len();
    crate::learnings::file_screens(
        store,
        &tries,
        screens,
        config.scan.then_some(config.scan_block_records),
    );
    for filed in &screens[before..] {
        progress.observe(&filed.uuid);
    }
    // One recorder call per scan: coverage for every visit it estimated, and
    // the scan's own time only when it computed (a cache hit is not timed).
    let scanned: Vec<crate::throughput::VisitKind> = outcome
        .predictions
        .iter()
        .map(|p| crate::throughput::VisitKind::of_visit(&p.uuid))
        .collect();
    funnel.record_scan(outcome.ms, &scanned, !from_cache);
    journal::append(
        journal_path,
        &Event::Scan {
            predicted: outcome.predictions.len(),
            unmodeled: outcome.unmodeled.len(),
            promising,
            records: outcome.record_count,
            block_records: config.scan_block_records,
            ms: outcome.ms,
            baseline_error: outcome.baseline_error,
            back_test_rows: outcome.back_test.matched,
            back_test_gap: outcome.back_test.mean_abs_gap,
            back_test_auc: outcome.back_test.auc,
        },
    )?;

    let covered: HashSet<String> = outcome.predictions.iter().map(|p| p.uuid.clone()).collect();
    Ok(Ok((crate::scan::ScanIndex::of(&outcome), covered, scan_ms)))
}

/// File one screen-coverage record per checked candidate and journal the count.
///
/// Coverage only: nothing filed here accepts or rejects a prune. Store faults
/// warn inside [`file_screens`], so a learnings IO fault can never fail the run
/// — only the journal write, which is the run's own audit trail, can.
///
/// `progress` sees only the records that were actually filed (Issue #77): a
/// record a store fault dropped is not coverage this run added.
fn file_batch_screens(
    store: Option<&LearningsStore>,
    screens: &mut Vec<Screened>,
    progress: &mut crate::coverage::ScreenProgress,
    coverage: &[ScreenTry<'_>],
    journal_path: &std::path::Path,
    batch: u64,
    scan_block_records: Option<usize>,
) -> Result<(), String> {
    let before = screens.len();
    let n = file_screens(store, coverage, screens, scan_block_records);
    for filed in &screens[before..] {
        progress.observe(&filed.uuid);
    }
    if n > 0 {
        log::detail(&format!("screens: filed {n} screen record(s)"));
    }
    journal::append(journal_path, &Event::Screened { batch, screened: n })
}

/// File one verdict per individually scored uuid, plus the winner's cuts.
///
/// `outcome` still says which candidate won the cohort, but every individual
/// now carries the delta the scorer actually returned for it alone
/// (Issue #52). A cut that comfortably beat `min_improvement` and merely lost
/// its cohort is therefore recorded as the confirmed win it is, and stops being
/// suppressed fleet-wide for seven days as if it had failed.
fn file_full_outcome(
    store: Option<&LearningsStore>,
    known: &mut Vec<crate::learnings::Learning>,
    sampled: &[SampledWinner],
    full: &FullOutcome,
    scan_block_records: Option<usize>,
) {
    // A winning **group** confers nothing on a member's own verdict
    // (Issue #108): the neuron was judged alone in this very cohort, and its
    // own delta is what that verdict records. Marking it accepted here would
    // file a standing win — replayable as a lone cut — on evidence about its
    // neighbours, which is the mistake this whole design avoids.
    let win: HashSet<&str> = full
        .winner
        .as_ref()
        .filter(|w| w.candidate.kind != "group")
        .map(|w| w.candidate.uuids.iter().map(String::as_str).collect())
        .unwrap_or_default();
    let mut verdicts = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for w in sampled {
        let Some(scored) = full
            .individuals
            .iter()
            .find(|i| i.uuids.first() == Some(&w.candidate.uuid))
        else {
            continue;
        };
        seen.insert(w.candidate.uuid.as_str());
        verdicts.push(Verdict {
            uuid: w.candidate.uuid.as_str(),
            kind: w.candidate.kind,
            outcome: if win.contains(w.candidate.uuid.as_str()) {
                Outcome::Accepted
            } else {
                Outcome::Rejected
            },
            full_delta: Some(scored.delta),
            group: None,
        });
    }
    // Every group the cohort scored is filed as the neighbourhood it was, won
    // or lost (Issue #108). Every member carries the whole membership, so
    // replay rebuilds the plan rather than retrying members that each lose
    // alone — and a rejected group drops out of `confirmed_groups`, which is
    // what stops a replayed plan being re-scored on every pass to the deadline.
    // The verdict is keyed on the membership, never on the neuron: it says
    // nothing about whether that neuron comes out on its own.
    for scored in &full.groups {
        let accepted = full
            .winner
            .as_ref()
            .is_some_and(|w| w.candidate.uuids == scored.uuids);
        for uuid in &scored.uuids {
            verdicts.push(Verdict {
                uuid: uuid.as_str(),
                kind: crate::sweep::CandidateKind::Group,
                outcome: if accepted {
                    Outcome::Accepted
                } else {
                    Outcome::Rejected
                },
                // The group's own full-corpus delta, which belongs to the
                // membership this record is keyed on — not to the neuron in
                // the `uuid` field. A neighbourhood that beat the incumbent
                // but lost the cohort is therefore replayable later, exactly
                // as a confirmed single cut is; filing `None` would store a
                // genuine improvement as a failure.
                full_delta: Some(scored.delta),
                group: Some(&scored.uuids[..]),
            });
        }
    }
    if let Some(winner) = &full.winner {
        // A winning bundle's members are filed too, unless the group loop above
        // already covered them.
        let group = (winner.candidate.kind == "group").then_some(&winner.candidate.uuids[..]);
        if group.is_none() {
            for uuid in &winner.candidate.uuids {
                if seen.contains(uuid.as_str()) {
                    continue;
                }
                verdicts.push(Verdict {
                    uuid: uuid.as_str(),
                    kind: assumed_kind(uuid),
                    outcome: Outcome::Accepted,
                    // Measured only inside the winning bundle, so its
                    // individual contribution is unknown — never guess it.
                    full_delta: None,
                    group: None,
                });
            }
        }
    }
    let n = file_verdicts(store, &verdicts, known, scan_block_records);
    if n > 0 {
        log::detail(&format!("learnings: filed {n} full-corpus verdict(s)"));
    }
}

/// What an accept stamped on the `ockham` check-in tag.
///
/// Kept so a coverage tail can re-stamp the tag with the coverage the run
/// finished on (Issue #91): the accept publishes `best.json` before the tail
/// screens anything, and the tag's `sweep X/Y` is meant to agree with the
/// run's end-of-loop coverage rather than to freeze at the moment of the cut.
struct StampedAccept {
    accepts: u64,
    /// Search batches attempted when the accept landed.
    ///
    /// The re-stamp keeps this figure rather than the run's final count: the
    /// tag renders it as `N accepts / M batches`, and a coverage tail's batches
    /// bought no accept, so folding them in would inflate the fleet's own
    /// health signal (Issue #91).
    experiments: u64,
    score: f64,
    error: f64,
    /// The scorer's growth penalty for the accepted creature, which the next
    /// feasibility scan infers the growth cost from.
    complexity_penalty: f64,
    last: &'static str,
    origin: &'static str,
    cuts: usize,
    checksum: String,
}

/// Journal what the cascade dry-run predicted beside what the accept removed.
///
/// The prediction is topology-only and the accepted creature is whatever the
/// scorer actually preferred — an IDENTITY collapse, a constant substitution
/// that keeps the edge, or a bundle — so the two legitimately differ. Recording
/// both is what makes the ranking signal auditable rather than assumed
/// (Issue #106).
fn journal_cascade(
    path: &std::path::Path,
    before: &CreatureExport,
    after: &CreatureExport,
    uuids: &[String],
    kind: &str,
) -> Result<(), String> {
    let estimate = crate::cascade::estimate_cut(before, uuids);
    let opening = crate::ablation::StructureSnapshot::of(before);
    let closing = crate::ablation::StructureSnapshot::of(after);
    let actual_growth_units = opening.growth_units - closing.growth_units;
    // Signed, so a transform that adds structure on one axis while its growth
    // units still fall is recorded as the addition it is (a collapse rewiring
    // a fan-in × fan-out neuron can do exactly that).
    let removed = |before: usize, after: usize| before as i64 - after as i64;
    log::detail(&format!(
        "cascade: {kind} estimated {:.1} growth units, removed {actual_growth_units:.1}",
        estimate.growth_units
    ));
    journal::append(
        path,
        &Event::Cascade {
            kind: kind.to_string(),
            cuts: uuids.len(),
            estimated_hidden: estimate.hidden_neurons(),
            estimated_synapses: estimate.synapses,
            estimated_growth_units: estimate.growth_units,
            actual_hidden: removed(opening.hidden_neurons, closing.hidden_neurons),
            actual_synapses: removed(opening.synapses, closing.synapses),
            actual_growth_units,
        },
    )
}

/// Write the tagged creature to `best.json` and to the winners archive.
fn publish_best(
    config: &OckhamConfig,
    meta: &CreatureMeta,
    creature: &CreatureExport,
    checksum: &str,
) -> Result<(), String> {
    let tagged = meta
        .serialize_with(creature, true)
        .map_err(|e| format!("tag best.json: {e}"))?;
    std::fs::write(config.output_dir.join("best.json"), &tagged)
        .map_err(|e| format!("best.json: {e}"))?;
    let winners_dir = config.output_dir.join("winners");
    if let Err(e) = std::fs::create_dir_all(&winners_dir)
        .and_then(|_| std::fs::write(winners_dir.join(format!("{checksum}.json")), &tagged))
    {
        log::warn(&format!("winners archive not written: {e}"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_local_win(
    config: &OckhamConfig,
    corpus: &crate::corpus::CorpusInfo,
    workspace: &std::path::Path,
    meta: &mut CreatureMeta,
    incumbent: &mut Incumbent,
    activation: &mut ActivationStats,
    merges: &mut MergeIndex,
    accepts: &mut u64,
    experiments: u64,
    opening_score: f64,
    current_score: &mut f64,
    win: LocalWinner,
    phase: &'static str,
    screens: Option<&[Screened]>,
    opening_hidden: usize,
) -> Result<StampedAccept, String> {
    // First, so a refused win journals, stamps, and publishes nothing (Issue #328).
    crate::incumbent::guard_frozen(&incumbent.creature, &win.creature)
        .map_err(|e| format!("refusing local win: {e}"))?;
    let last = win.candidate.kind;
    let cuts = win.candidate.uuids.len();
    // A replayed neighbourhood is stamped as the group it is, not as a bundle
    // (Issue #108): the two are rebuilt by different transforms, and the tag is
    // what a reader of `best.json` has to tell them apart by.
    let origin = match (phase, last, cuts) {
        ("replay", "group", _) => "replay-group",
        ("replay", _, n) if n > 1 => "replay-bundle",
        ("replay", _, _) => "replay",
        _ => "search",
    };
    *current_score = win.candidate.score;
    *accepts += 1;
    // Before the incumbent is replaced: the estimate that ranked this cut was
    // made against the creature being cut, so it is checked against the same
    // one (Issue #106).
    journal_cascade(
        &config.output_dir.join("experiments.jsonl"),
        &incumbent.creature,
        &win.creature,
        &win.candidate.uuids,
        last,
    )?;
    meta.retain_neurons(&win.creature);
    // Coverage over the creature we are about to publish, so the tag agrees
    // with the run's end-of-loop coverage journal. Absent without a screen
    // store: there is no coverage state to report.
    let coverage = screens.map(|screens| {
        let tagged_uuids: HashSet<String> = meta.neuron_tags.keys().cloned().collect();
        let hidden = win
            .creature
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "hidden")
            .count();
        crate::coverage::coverage(
            &win.creature,
            &tagged_uuids,
            screens,
            opening_hidden.saturating_sub(hidden),
        )
    });
    meta.stamp_acceptance(&OckhamProgress {
        accepts: *accepts,
        experiments,
        opening: opening_score,
        score: *current_score,
        error: win.candidate.error,
        last,
        origin,
        cuts,
        coverage,
        // Named only where there is coverage to scope: the clause qualifies the
        // percentage, so without one there is nothing to qualify (Issue #102).
        epoch: coverage.map(|_| corpus.identity.as_str()),
    });
    publish_best(config, meta, &win.creature, &win.checksum)?;
    let stamped = StampedAccept {
        accepts: *accepts,
        experiments,
        score: *current_score,
        error: win.candidate.error,
        complexity_penalty: win.candidate.complexity_penalty,
        last,
        origin,
        cuts,
        checksum: win.checksum.clone(),
    };
    *incumbent =
        Incumbent::from_creature(win.creature, "ockham-best").map_err(|e| e.to_string())?;
    log::ok(&format!(
        "accepted local win score={} Δ={:.3e} hidden={}",
        *current_score,
        win.candidate.delta,
        incumbent.hidden_neurons()
    ));
    *activation = ensure_activation_stats(
        incumbent,
        &config.training_data,
        corpus,
        workspace,
        crate::stats::DEFAULT_CHUNK_RECORDS,
        &config.stats_sample_spec(),
    )?;
    // The creature moved, so the signatures measured against the old one no
    // longer describe it. Rediscovering here is what stops a stale proposal
    // naming a survivor the accept has already removed (#109).
    *merges = build_merge_index(config, activation);
    Ok(stamped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baseline::fake::ScriptedScorer;
    use crate::clock::ManualClock;
    use crate::corpus::write_bin_file;
    use crate::coverage::Coverage;
    use crate::fixtures::identity_creature_json;
    use neat_core::training_data::TrainingDataConfig;
    use std::time::Duration;

    /// Loop-test configuration defaults, with the exact cleanup pre-pass off.
    ///
    /// Issue #110 turned the pre-pass on by default. These fixtures are hidden
    /// IDENTITY creatures built to exercise the *sampled* path, and
    /// canonicalising one first collapses the very neurons the sweep is meant
    /// to screen — so the loop tests opt out and the pre-pass is covered by its
    /// own tests, here and in `canonical`.
    fn test_defaults() -> OckhamConfig {
        OckhamConfig {
            exact_cleanup: false,
            // The run-loop tests below exercise the sampled screen and the
            // promotion path against scripted scorers; the feasibility scan
            // has its own tests in `crate::scan` and the dedicated loop tests
            // below. Off by default so a scripted score is never mistaken for
            // a prediction.
            scan: false,
            ..OckhamConfig::default()
        }
    }

    fn config(tmp: &std::path::Path) -> OckhamConfig {
        let creature = tmp.join("creature.json");
        std::fs::write(&creature, identity_creature_json(1, 1)).unwrap();
        let train = tmp.join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.join("out"),
            timeout: Duration::from_secs(60),
            ..test_defaults()
        }
    }

    #[test]
    fn baseline_gate_writes_workspace_and_does_not_prune() {
        let tmp = tempfile::tempdir().unwrap();
        // One experiment: the creature has no hidden neuron to cut, and since
        // Issue #182 the one edge it carries — out of `input-0`, which the
        // razor used to refuse — is a candidate the shared engine builds. A
        // flat scorer never accepts it, so without the cap the run would spend
        // its whole budget recycling that single visit (#77).
        let cfg = OckhamConfig {
            max_experiments: Some(1),
            ..config(tmp.path())
        };
        let before = std::fs::read(&cfg.creature).unwrap();
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.9, 0.1)).unwrap();
        assert_eq!(run.optimisation, "complete");
        assert_eq!(run.stop_reason, "max-experiments");
        assert_eq!(run.baseline.score, 0.9);
        assert!(cfg.output_dir.join("best.json").exists());
        assert!(run.workspace.join("incumbent.json").exists());
        assert!(run.workspace.join("baseline.json").exists());
        // No hidden neuron to measure, but the inputs are still scanned: an
        // `input -> output` edge is a prune candidate and a cut folds its
        // source's mean (#134, was skipped outright under #44).
        assert_eq!(run.activation.record_count, 2);
        assert_eq!(run.activation.corpus_record_count, 2);
        assert!(run.activation.neurons.is_empty());
        assert_eq!(run.activation.inputs.len(), 1);
        assert_eq!(std::fs::read(&cfg.creature).unwrap(), before);
        assert_eq!(
            std::fs::read(cfg.output_dir.join("best.json")).unwrap(),
            before
        );
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(journal.contains("\"record\":\"start\""));
        assert!(journal.contains("\"record\":\"stop\""));
    }

    /// Issue #321: with the scan on, every visit is checked under the
    /// `estimated` state, the journal records the scan, and a search whose
    /// predictions all sit under `--min-improvement` stops as `scan-complete`
    /// rather than `no-candidates`.
    #[test]
    fn a_scan_estimates_every_visit_and_stops_scan_complete_when_nothing_is_promising() {
        let tmp = tempfile::tempdir().unwrap();
        let learnings_dir = tmp.path().join("learnings");
        let cfg = OckhamConfig {
            scan: true,
            scan_block_records: 64,
            min_improvement: 1.0, // above every prediction on this fixture
            max_experiments: Some(4),
            learnings_dir: Some(learnings_dir.clone()),
            learnings_host: Some("t".into()),
            ..config(tmp.path())
        };
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.9, 0.1)).unwrap();
        assert_eq!(run.stop_reason, "scan-complete", "{run:?}");
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(journal.contains("\"record\":\"scan\""), "{journal}");
        assert!(journal.contains("\"promising\":0"), "{journal}");
        // Every eligible visit carries an `estimated` screen record, under a
        // state apart from `scored`.
        let store = screens_store(&learnings_dir, &cfg.training_data);
        let records = store.load_screens().unwrap();
        assert!(!records.is_empty(), "the scan files estimated records");
        assert!(
            records
                .iter()
                .all(|r| r.kind == crate::scan::SCREEN_KIND_ESTIMATED),
            "{records:?}"
        );
        // Attribution (GRQ scan-block rotation): every record names the block
        // size the scan ran with, and the journal's scan record does too.
        assert!(
            records.iter().all(|r| r.scan_block_records == Some(64)),
            "{records:?}"
        );
        assert!(journal.contains("\"block_records\":64"), "{journal}");
        // The journal's coverage record carries the scan stage of the funnel:
        // every eligible visit was estimated, and the full-rescan ETA is the
        // scan's own one-pass figure. (The rendered `scan:` / `est/h` lines in
        // coverage.txt are asserted end-to-end in the CLI test, where a real
        // process always measures wall clock — this in-process run can finish
        // inside one millisecond, which the throughput contract reads as
        // "measured nothing".)
        let coverage_event: serde_json::Value = journal
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .find(|v: &serde_json::Value| v["record"] == "coverage")
            .expect("the run journals coverage");
        let funnel = &coverage_event["throughput"]["funnel"];
        assert_eq!(funnel["scanEstimated"]["total"], 1, "{coverage_event}");
        // The ETA renders `null` when the in-process run finished inside one
        // millisecond — "measured no wall clock" — which is exactly the
        // throughput contract; the scan stage itself is what must be counted.
        assert!(
            coverage_event["throughput"]["scoredRescanHours"].is_null()
                || coverage_event["throughput"]["scoredRescanHours"].is_number(),
            "{coverage_event}"
        );
    }

    /// Issue #321: a prediction at or above `--min-improvement` is proposed
    /// straight to full scoring, best first — no sampled screen in between —
    /// and the scorer's verdict is compared against the prediction in
    /// `scan-calibration.jsonl`.
    #[test]
    fn a_scan_proposal_goes_straight_to_full_scoring_and_is_calibrated() {
        let tmp = tempfile::tempdir().unwrap();
        let learnings_dir = tmp.path().join("learnings");
        // The flat fixture with targets pinned to the input mean: cutting the
        // single `input -> output` edge folds the mean (1.5) into the output
        // bias, which reads the targets exactly — the scan predicts a clear
        // win, and a floor of zero sends it to the cohort.
        let creature = tmp.path().join("creature.json");
        std::fs::write(&creature, identity_creature_json(1, 1)).unwrap();
        let train = tmp.path().join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.5f32]), (vec![2.0], vec![1.5])],
        )
        .unwrap();
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            scan: true,
            scan_block_records: 64,
            min_improvement: 0.0,
            max_experiments: Some(2),
            learnings_dir: Some(learnings_dir.clone()),
            learnings_host: Some("t".into()),
            timeout: Duration::from_secs(30),
            ..test_defaults()
        };
        // The scripted scorer accepts the proposal: the cut applies, the
        // incumbent changes, and the scan re-runs for the new creature.
        let run = establish_run(
            &cfg,
            &ScriptedScorer {
                baseline_score: 0.50,
                candidate_score: Some(0.80),
                ..ScriptedScorer::ok(0.50, 0.50)
            },
        )
        .unwrap();
        assert!(
            run.accepts >= 1,
            "the scan proposal must be accepted: {run:?}"
        );
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(journal.contains("\"record\":\"scan\""), "{journal}");
        // The calibration file records the predicted Δ against the scorer's Δ
        // for the proposal the cohort judged.
        let calibration =
            std::fs::read_to_string(cfg.output_dir.join("scan-calibration.jsonl")).unwrap();
        assert!(!calibration.trim().is_empty(), "a calibration row is filed");
        let row: serde_json::Value =
            serde_json::from_str(calibration.lines().next().unwrap()).unwrap();
        assert!(row.get("predictedDeltaScore").is_some(), "{row}");
        assert!(row.get("scoredDelta").is_some(), "{row}");
        assert!(row.get("gap").is_some(), "{row}");
        // A scan cache was written for the incumbent, keyed by checksum and
        // corpus. The accepted cut emptied the creature, so the loop ends
        // before a re-scan would run.
        let scan_files = std::fs::read_dir(cfg.output_dir.join("workspace"))
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("scan.v"))
            .count();
        assert_eq!(scan_files, 1, "one scan cache per scanned incumbent");
    }

    /// Scores as the real scorer does: the mean squared error over the whole
    /// corpus, and a growth penalty of [`Self::GROWTH_COST`] taken from the
    /// creature's own structure, so both move when a cut is accepted.
    struct MeasuringScorer;

    impl MeasuringScorer {
        const GROWTH_COST: f64 = 1e-7;
    }

    impl crate::scorer::DirectoryScorer for MeasuringScorer {
        fn score_directory(
            &self,
            creature_dir: &std::path::Path,
            training_dir: &std::path::Path,
            _mode: crate::scorer::ScorerMode,
        ) -> Result<
            std::collections::BTreeMap<String, crate::scorer::ScoreResult>,
            crate::scorer::ScorerError,
        > {
            let mut results = std::collections::BTreeMap::new();
            for entry in std::fs::read_dir(creature_dir).unwrap() {
                let path = entry.unwrap().path();
                let text = std::fs::read_to_string(&path).unwrap();
                let creature = neat_core::parse_creature_json(&text).unwrap();
                let mut network = neat_core::compile_creature(&creature).unwrap();
                let shape = TrainingDataConfig::new(creature.input, creature.output);
                let mut total = 0.0;
                let records = crate::corpus::for_each_chunk(training_dir, &shape, 64, |chunk| {
                    for (input, target) in chunk
                        .inputs
                        .chunks(creature.input)
                        .zip(chunk.targets.chunks(creature.output))
                    {
                        let output = network.activate(input, creature.output);
                        total += neat_core::loss::mse_record(target, &output);
                    }
                    Ok(())
                })
                .unwrap();
                let error = total / records as f64;
                let complexity_penalty = neat_core::score::complexity_penalty(
                    &neat_core::score::compute_score_components(&creature).unwrap(),
                    Self::GROWTH_COST,
                );
                results.insert(
                    path.file_stem().unwrap().to_string_lossy().into_owned(),
                    crate::scorer::ScoreResult {
                        score: 1.0 - error - complexity_penalty,
                        error,
                        complexity_penalty,
                        record_count: records,
                        sample_rate: None,
                        gpu_backend: None,
                        cost_name: Some("MSE".into()),
                        time_taken: 0.0,
                    },
                );
            }
            Ok(results)
        }

        fn identity(&self) -> String {
            "measuring".into()
        }
    }

    /// A scan after an accept is checked against, and priced from, the score of
    /// the creature that was accepted. The opening baseline belongs to a
    /// creature that no longer stands: its error reads as a forward-pass
    /// disagreement, and its penalty over the smaller creature's structure
    /// reads as a growth cost the scorer never applied.
    #[test]
    fn a_scan_after_an_accept_uses_the_accepted_creatures_score() {
        let tmp = tempfile::tempdir().unwrap();
        let creature = tmp.path().join("creature.json");
        std::fs::write(
            &creature,
            neat_core::creature_to_json(&crate::fixtures::wide_creature(1, 4, "TANH")).unwrap(),
        )
        .unwrap();
        let train = tmp.path().join("train");
        std::fs::create_dir(&train).unwrap();
        // A constant target, so every hidden neuron only does harm and a cut
        // moves the error as well as the penalty.
        let records: Vec<(Vec<f32>, Vec<f32>)> = (0..16)
            .map(|i| (vec![i as f32 / 4.0], vec![0.2f32]))
            .collect();
        write_bin_file(&train.join("0.bin"), &records).unwrap();
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            scan: true,
            scan_block_records: 64,
            candidates: 1,
            max_experiments: Some(3),
            // A re-scan needs more than 30 seconds left on the budget.
            timeout: Duration::from_secs(300),
            ..test_defaults()
        };
        let run = establish_run(&cfg, &MeasuringScorer).unwrap();
        assert!(run.accepts >= 1, "a cut must be accepted: {run:?}");

        let scans: Vec<serde_json::Value> = std::fs::read_dir(cfg.output_dir.join("workspace"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("scan.v")
            })
            .map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
            .collect();
        assert!(
            scans.len() >= 2,
            "the accepted creature must be scanned too"
        );
        for scan in &scans {
            let checksum = &scan["incumbentChecksum"];
            let scanned = scan["baselineError"].as_f64().unwrap();
            let scored = scan["scoredBaselineError"].as_f64().unwrap();
            assert!(
                (scanned - scored).abs() <= crate::scan::CALIBRATION_WARN_GAP,
                "{checksum}: the scan read {scanned} but was checked against {scored}"
            );
            let growth_cost = scan["growthCost"].as_f64().unwrap();
            assert!(
                (growth_cost / MeasuringScorer::GROWTH_COST - 1.0).abs() < 1e-9,
                "{checksum}: growth cost {growth_cost:e}"
            );
        }
    }

    /// Issue #321: a second run over the same creature, corpus and stats
    /// sample reuses the cached predictions instead of re-scanning.
    /// A run with `--scan=false` files records that carry no block size: the
    /// field is `None`, so fleet records stay attributable without inventing a
    /// scan that never ran.
    #[test]
    fn a_scan_off_run_files_no_block_size() {
        let tmp = tempfile::tempdir().unwrap();
        let learnings_dir = tmp.path().join("learnings");
        let cfg = OckhamConfig {
            scan: false,
            max_experiments: Some(1),
            learnings_dir: Some(learnings_dir.clone()),
            learnings_host: Some("t".into()),
            ..config(tmp.path())
        };
        establish_run(&cfg, &ScriptedScorer::ok(0.9, 0.1)).unwrap();
        let store = screens_store(&learnings_dir, &cfg.training_data);
        for record in store.load_screens().unwrap() {
            assert_eq!(
                record.scan_block_records, None,
                "a scan-off record must not name a block size: {record:?}"
            );
        }
    }

    #[test]
    fn a_scan_cache_is_reused_by_the_next_run() {
        let tmp = tempfile::tempdir().unwrap();
        let make = |_name: &str| OckhamConfig {
            scan: true,
            scan_block_records: 64,
            min_improvement: 1.0,
            max_experiments: Some(1),
            output_dir: tmp.path().join("out"),
            creature: tmp.path().join("creature.json"),
            training_data: tmp.path().join("train"),
            seed: Some(7),
            timeout: Duration::from_secs(30),
            learnings_dir: None,
            ..test_defaults()
        };
        let cfg = make("first");
        // Reuse the fixture files `config()` built.
        std::fs::write(&cfg.creature, identity_creature_json(1, 1)).unwrap();
        std::fs::create_dir(&cfg.training_data).unwrap();
        write_bin_file(
            &cfg.training_data.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        establish_run(&cfg, &ScriptedScorer::ok(0.9, 0.1)).unwrap();
        let cache = std::fs::read_dir(cfg.output_dir.join("workspace"))
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("scan.v")
            })
            .expect("the first run writes a scan cache");
        // Tamper with a count only the cache carries. A recomputed scan reads
        // the fixture's records afresh, so a journalled count of TAMPERED can
        // only come from the cache the second run loaded.
        const TAMPERED: u64 = 1_234_567;
        let mut cached: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cache).unwrap()).unwrap();
        cached["recordCount"] = serde_json::json!(TAMPERED);
        std::fs::write(&cache, serde_json::to_string(&cached).unwrap()).unwrap();
        establish_run(&cfg, &ScriptedScorer::ok(0.9, 0.1)).unwrap();
        assert!(
            cache.exists(),
            "the cache must survive a re-run over the same keys"
        );
        // Both runs journal a scan; the second one reads the cache, so the
        // second scan event carries no wall time of its own.
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        let scan_ms: Vec<u64> = journal
            .lines()
            .filter(|l| l.contains("\"record\":\"scan\""))
            .filter_map(|l| {
                let v: serde_json::Value = serde_json::from_str(l).ok()?;
                v.get("ms").and_then(|m| m.as_u64())
            })
            .collect();
        assert_eq!(scan_ms.len(), 2, "{journal}");
        assert_eq!(
            scan_ms[1], 0,
            "the cached scan costs no scan time: {journal}"
        );
        // The second scan event reports the record count the loaded cache
        // carried, not a fresh read of the fixture.
        let scan_records: Vec<u64> = journal
            .lines()
            .filter(|l| l.contains("\"record\":\"scan\""))
            .filter_map(|l| {
                let v: serde_json::Value = serde_json::from_str(l).ok()?;
                v.get("records").and_then(|r| r.as_u64())
            })
            .collect();
        assert_eq!(scan_records.len(), 2, "{journal}");
        assert_eq!(
            scan_records[1], TAMPERED,
            "the second run must read the cache, not re-scan: {journal}"
        );
    }

    /// A clock that cancels the run's token on its `at`-th read. The run's
    /// reads before its first pass are fixed, and the ninth is the read just
    /// before the feasibility scan (line ~1918), so `at: 9` cancels the run
    /// immediately ahead of the scan rather than at the top of the loop. The
    /// first loop pass replays and ends without scanning, so the scan is
    /// reached on the second pass.
    struct CancelOnNthRead {
        inner: ManualClock,
        token: CancelToken,
        at: usize,
        reads: std::sync::atomic::AtomicUsize,
    }

    impl Clock for CancelOnNthRead {
        fn now(&self) -> Instant {
            let read = self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            if read == self.at {
                self.token.cancel();
            }
            self.inner.now()
        }
    }

    /// A cancel that lands inside the feasibility scan ends the run as
    /// `cancelled`, with `best.json` written, rather than failing it.
    #[test]
    fn a_cancel_during_the_scan_ends_the_run_cancelled_not_failed() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = OckhamConfig {
            scan: true,
            scan_block_records: 64,
            min_improvement: 1.0,
            max_experiments: Some(1),
            output_dir: tmp.path().join("out"),
            creature: tmp.path().join("creature.json"),
            training_data: tmp.path().join("train"),
            seed: Some(7),
            timeout: Duration::from_secs(30),
            learnings_dir: None,
            ..test_defaults()
        };
        std::fs::write(&cfg.creature, identity_creature_json(1, 1)).unwrap();
        std::fs::create_dir(&cfg.training_data).unwrap();
        write_bin_file(
            &cfg.training_data.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        let token = CancelToken::new();
        let clock = CancelOnNthRead {
            inner: ManualClock::new(),
            token: token.clone(),
            at: 9,
            reads: std::sync::atomic::AtomicUsize::new(0),
        };
        let run = establish_run_with_token(&cfg, &ScriptedScorer::ok(0.9, 0.1), &clock, &token)
            .expect("a cancel mid-scan is a graceful stop, not a failed run");
        assert_eq!(run.stop_reason, "cancelled");
        assert!(cfg.output_dir.join("best.json").is_file());
    }

    /// A clock that jumps an hour forward on its `at`-th read and on every read
    /// after, so the run's deadline has passed by the time the scan reads it.
    struct JumpOnNthRead {
        inner: ManualClock,
        at: usize,
        reads: std::sync::atomic::AtomicUsize,
    }

    impl Clock for JumpOnNthRead {
        fn now(&self) -> Instant {
            let read = self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            let now = self.inner.now();
            if read >= self.at {
                now + Duration::from_secs(3600)
            } else {
                now
            }
        }
    }

    /// A run whose deadline passes inside the feasibility scan ends as
    /// `timeout`, with `best.json` written, rather than failing.
    #[test]
    fn a_deadline_during_the_scan_ends_the_run_timeout_not_failed() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = OckhamConfig {
            scan: true,
            scan_block_records: 64,
            min_improvement: 1.0,
            max_experiments: Some(1),
            output_dir: tmp.path().join("out"),
            creature: tmp.path().join("creature.json"),
            training_data: tmp.path().join("train"),
            seed: Some(7),
            timeout: Duration::from_secs(30),
            learnings_dir: None,
            ..test_defaults()
        };
        std::fs::write(&cfg.creature, identity_creature_json(1, 1)).unwrap();
        std::fs::create_dir(&cfg.training_data).unwrap();
        write_bin_file(
            &cfg.training_data.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        let token = CancelToken::new();
        // The ninth read is the one just before the feasibility scan (see
        // `CancelOnNthRead`), so the scan starts with the deadline already past.
        let clock = JumpOnNthRead {
            inner: ManualClock::new(),
            at: 9,
            reads: std::sync::atomic::AtomicUsize::new(0),
        };
        let run = establish_run_with_token(&cfg, &ScriptedScorer::ok(0.9, 0.1), &clock, &token)
            .expect("a deadline mid-scan is a graceful stop, not a failed run");
        assert_eq!(run.stop_reason, "timeout");
        assert!(cfg.output_dir.join("best.json").is_file());
    }

    #[test]
    fn hidden_creature_can_accept_a_local_win_and_restart_the_sweep() {
        let tmp = tempfile::tempdir().unwrap();
        let creature = tmp.path().join("creature.json");
        let c = crate::fixtures::creature(
            1,
            1,
            vec![
                crate::fixtures::neuron("hidden", "h1", 0.0, Some("IDENTITY")),
                crate::fixtures::neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                crate::fixtures::synapse("input-0", "h1", 1.0),
                crate::fixtures::synapse("h1", "output-0", 1.0),
            ],
        );
        std::fs::write(&creature, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let train = tmp.path().join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        let cfg = OckhamConfig {
            creature: creature.clone(),
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(4),
            seed: Some(1),
            candidates: 8,
            ..test_defaults()
        };
        let before = std::fs::read(&creature).unwrap();
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert!(run.accepts >= 1, "accepts={}", run.accepts);
        assert!(run.cumulative_delta > 0.0);
        assert_eq!(std::fs::read(&creature).unwrap(), before);
        assert!(cfg.output_dir.join("experiments.jsonl").exists());
        assert!(
            cfg.output_dir
                .join("winners")
                .read_dir()
                .unwrap()
                .next()
                .is_some()
        );
    }

    #[test]
    fn scorer_failure_does_not_write_best() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = config(tmp.path());
        let failing = ScriptedScorer {
            fail_with: Some("nope".into()),
            ..Default::default()
        };
        assert!(establish_run(&cfg, &failing).is_err());
        assert!(!cfg.output_dir.join("best.json").exists());
    }

    fn two_hidden_paths(tmp: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
        hidden_paths(tmp, &["h_a", "h_b"])
    }

    /// Creature with one parallel hidden IDENTITY neuron per uuid.
    fn hidden_creature(uuids: &[&str]) -> CreatureExport {
        hidden_creature_with(uuids, "IDENTITY")
    }

    /// [`hidden_creature`] with every hidden neuron under `squash`. A hidden
    /// `IDENTITY` is a pass-through core splices out of *any* candidate it
    /// builds since neat-core 0.22.0 (Issue #221), so one accepted cut can
    /// retire every relay at once; a test that counts one neuron per accept
    /// asks for a squash the splice leaves in place.
    fn hidden_creature_with(uuids: &[&str], squash: &str) -> CreatureExport {
        // Inside the band that already lost (Issue #308), so no edge into the
        // output is a ranked one: these fixtures are about batches of many
        // candidates, and a ranked edge is a batch of its own.
        hidden_creature_weighted(uuids, squash, crate::ordering::RANKED_EDGE_LOST_BAND.0)
    }

    /// [`hidden_creature_with`] with every hidden-to-output edge at `out_weight`.
    /// At weight 1.0 those edges are ranked edges (Issue #308).
    fn hidden_creature_weighted(uuids: &[&str], squash: &str, out_weight: f64) -> CreatureExport {
        let mut neurons: Vec<neat_core::NeuronExport> = uuids
            .iter()
            .map(|u| crate::fixtures::neuron("hidden", u, 0.0, Some(squash)))
            .collect();
        neurons.push(crate::fixtures::neuron(
            "output",
            "output-0",
            0.0,
            Some("IDENTITY"),
        ));
        let mut synapses = Vec::new();
        for u in uuids {
            synapses.push(crate::fixtures::synapse("input-0", u, 1.0));
            synapses.push(crate::fixtures::synapse(u, "output-0", out_weight));
        }
        crate::fixtures::creature(1, 1, neurons, synapses)
    }

    /// [`hidden_creature`] written to disk, plus a training corpus.
    fn hidden_paths(
        tmp: &std::path::Path,
        uuids: &[&str],
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        hidden_paths_with(tmp, uuids, "IDENTITY")
    }

    /// [`hidden_paths`] built from [`hidden_creature_with`].
    fn hidden_paths_with(
        tmp: &std::path::Path,
        uuids: &[&str],
        squash: &str,
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let creature = tmp.join("creature.json");
        let c = hidden_creature_with(uuids, squash);
        std::fs::write(&creature, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let train = tmp.join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        (creature, train)
    }

    /// A creature the exact pre-pass can prove down: `h1 → h2` is a chain of
    /// hidden IDENTITY neurons, and both neurons carry check-in tags.
    fn tagged_identity_chain(tmp: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
        use crate::fixtures::{neuron, synapse};
        let c = crate::fixtures::creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("IDENTITY")),
                neuron("hidden", "h2", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 2.0),
                synapse("h1", "h2", 3.0),
                synapse("h2", "output-0", 1.0),
            ],
        );
        let mut value: serde_json::Value =
            serde_json::from_str(&neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let tag = |name: &str| serde_json::json!([{ "name": "grq", "value": name }]);
        value["tags"] = tag("run");
        for n in value["neurons"].as_array_mut().unwrap() {
            let uuid = n["uuid"].as_str().unwrap().to_string();
            n["tags"] = tag(&uuid);
        }
        let creature = tmp.join("creature.json");
        std::fs::write(&creature, serde_json::to_string_pretty(&value).unwrap()).unwrap();
        let train = tmp.join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        (creature, train)
    }

    /// Like [`tagged_identity_chain`], but `input-0 → h1 → r1 → r2 → output-0`
    /// so core makes at least two rewrites.
    fn tagged_relay_chain(tmp: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
        use crate::fixtures::{neuron, synapse};
        let c = crate::fixtures::creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("IDENTITY")),
                neuron("hidden", "r1", 0.0, Some("IDENTITY")),
                neuron("hidden", "r2", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 2.0),
                synapse("h1", "r1", 3.0),
                synapse("r1", "r2", 1.0),
                synapse("r2", "output-0", 1.0),
            ],
        );
        let creature = tmp.join("creature.json");
        std::fs::write(&creature, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let train = tmp.join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        (creature, train)
    }

    /// A scorer that counts how many times the run asked it to score.
    struct CountingScorer {
        inner: ScriptedScorer,
        calls: std::cell::Cell<usize>,
    }

    impl CountingScorer {
        fn new(score: f64, error: f64) -> Self {
            Self {
                inner: ScriptedScorer::ok(score, error),
                calls: std::cell::Cell::new(0),
            }
        }
    }

    impl crate::scorer::DirectoryScorer for CountingScorer {
        fn score_directory(
            &self,
            creature_dir: &std::path::Path,
            training_dir: &std::path::Path,
            mode: crate::scorer::ScorerMode,
        ) -> Result<
            std::collections::BTreeMap<String, crate::scorer::ScoreResult>,
            crate::scorer::ScorerError,
        > {
            self.calls.set(self.calls.get() + 1);
            self.inner.score_directory(creature_dir, training_dir, mode)
        }

        fn identity(&self) -> String {
            self.inner.identity()
        }
    }

    fn cleanup_config(
        creature: std::path::PathBuf,
        train: std::path::PathBuf,
        out: std::path::PathBuf,
        exact_cleanup: bool,
    ) -> OckhamConfig {
        OckhamConfig {
            creature,
            training_data: train,
            output_dir: out,
            timeout: Duration::from_secs(30),
            max_experiments: Some(0),
            seed: Some(1),
            exact_cleanup,
            ..OckhamConfig::default()
        }
    }

    #[test]
    fn the_exact_pre_pass_removes_provable_structure_before_the_first_screen() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = tagged_identity_chain(tmp.path());
        let source_before = std::fs::read(&creature).unwrap();
        let cfg = cleanup_config(creature.clone(), train, tmp.path().join("out"), true);
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.9, 0.1)).unwrap();

        let report = run.exact_cleanup.expect("the pre-pass reports");
        assert!(report.changed, "{}", report.summary());
        assert_eq!(report.before.hidden_neurons, 2);
        assert_eq!(
            report.after.hidden_neurons, 1,
            "core folds one relay: the input-fed one (weight 2.0) stays"
        );
        assert!(report.growth_units_saved > 0.0);
        assert!(report.rejected.is_empty(), "{:?}", report.rejected);
        assert_eq!(
            run.incumbent.hidden_neurons, 2,
            "the source is reported as it was"
        );

        // The report is on disk, deterministic and machine-readable.
        let filed: crate::canonical::CleanupReport = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join(EXACT_CLEANUP_FILE)).unwrap(),
        )
        .unwrap();
        assert_eq!(filed, report);

        // Journalled before anything statistical: it is the first record.
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        let line = journal.lines().next().unwrap();
        let raw: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(raw["record"], "exactCleanup");
        match serde_json::from_str::<Event>(line).unwrap() {
            Event::ExactCleanup {
                hidden_before,
                hidden_after,
                growth_units_saved,
                ..
            } => {
                assert_eq!((hidden_before, hidden_after), (2, 1));
                assert!(growth_units_saved > 0.0);
            }
            other => panic!("first journal record must be the cleanup: {other:?}"),
        }

        // `best.json` is the canonicalised creature, with the surviving
        // neuron's tags intact and the removed neurons' tags gone with them.
        let best: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        let neurons = best["neurons"].as_array().unwrap();
        assert_eq!(neurons.len(), 2, "{best}");
        assert_eq!(neurons[0]["uuid"], "h1");
        assert_eq!(neurons[0]["tags"][0]["value"], "h1");
        assert_eq!(neurons[1]["uuid"], "output-0");
        assert_eq!(neurons[1]["tags"][0]["value"], "output-0");
        assert_eq!(best["tags"][0]["value"], "run");
        // Core folds h2 into h1 → output-0 (weight 3 × 1); h1 is fed by an
        // observation input with weight 2.0, and core folds an input-fed relay
        // only at weight ±1 with a ±0 bias (NEAT-AI-core#864).
        let synapses = best["synapses"].as_array().unwrap();
        assert_eq!(synapses.len(), 2, "{best}");
        assert!((synapses[0]["weight"].as_f64().unwrap() - 2.0).abs() <= 1e-9);
        assert!((synapses[1]["weight"].as_f64().unwrap() - 3.0).abs() <= 1e-9);

        assert_eq!(
            std::fs::read(&creature).unwrap(),
            source_before,
            "the source creature is never written"
        );
    }

    #[test]
    fn the_exact_pre_pass_drops_the_branch_the_corpus_proves_untaken() {
        use crate::fixtures::{neuron, synapse, typed_synapse};
        let tmp = tempfile::tempdir().unwrap();
        let c = crate::fixtures::creature(
            2,
            1,
            vec![
                neuron("hidden", "h_pos", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_neg", 0.0, Some("TANH")),
                neuron("hidden", "m", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-1", "h_pos", 1.0),
                synapse("input-1", "h_neg", 1.0),
                typed_synapse("input-0", "m", 1.0, "condition"),
                typed_synapse("h_pos", "m", 1.0, "positive"),
                typed_synapse("h_neg", "m", 1.0, "negative"),
                synapse("m", "output-0", 1.0),
            ],
        );
        let creature = tmp.path().join("creature.json");
        std::fs::write(&creature, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let train = tmp.path().join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[
                (vec![2.0f32, 0.5], vec![0.5f32]),
                (vec![3.0, -1.0], vec![-1.0]),
            ],
        )
        .unwrap();

        let on = cleanup_config(creature.clone(), train.clone(), tmp.path().join("on"), true);
        let run = establish_run(&on, &ScriptedScorer::ok(0.9, 0.1)).unwrap();
        let report = run.exact_cleanup.expect("the pre-pass reports");
        assert!(
            report.rules.iter().any(|t| t.rule == "corpusDecidedIf"),
            "{:?}",
            report.rules
        );
        let best: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(on.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        let neurons = best["neurons"].as_array().unwrap();
        assert!(neurons.iter().all(|n| n["uuid"] != "h_neg"), "{best}");
        let into_m: Vec<_> = best["synapses"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["toUUID"] == "m" && (s["type"] == "condition" || s["type"] == "negative"))
            .collect();
        assert!(into_m.is_empty(), "{into_m:?}");

        // Positive control: with the pre-pass off the dead edge is still there.
        let off = cleanup_config(creature, train, tmp.path().join("off"), false);
        establish_run(&off, &ScriptedScorer::ok(0.9, 0.1)).unwrap();
        let kept: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(off.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        assert!(
            kept["synapses"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["fromUUID"] == "h_neg" && s["toUUID"] == "m"),
            "{kept}"
        );
    }

    #[test]
    fn the_exact_pre_pass_costs_one_comparison_score_not_one_per_rewrite() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = tagged_relay_chain(tmp.path());

        let with = CountingScorer::new(0.9, 0.1);
        let on = cleanup_config(creature.clone(), train.clone(), tmp.path().join("on"), true);
        let run = establish_run(&on, &with).unwrap();
        let report = run.exact_cleanup.expect("reports");
        assert!(report.changed);
        let applications: usize = report.rules.iter().map(|t| t.applications).sum();
        assert!(applications >= 2, "positive control: {:?}", report.rules);

        let without = CountingScorer::new(0.9, 0.1);
        let off = cleanup_config(creature, train, tmp.path().join("off"), false);
        let control = establish_run(&off, &without).unwrap();
        assert!(control.exact_cleanup.is_none());

        assert_eq!(
            with.calls.get(),
            without.calls.get() + 1,
            "the original and the compacted creature are each scored once"
        );
    }

    /// Scores a creature by its neuron count, so a compacted creature can be
    /// made to score lower (or higher) than the original.
    struct NeuronCountScorer {
        per_neuron: f64,
    }

    impl crate::scorer::DirectoryScorer for NeuronCountScorer {
        fn score_directory(
            &self,
            creature_dir: &std::path::Path,
            _training_dir: &std::path::Path,
            _mode: crate::scorer::ScorerMode,
        ) -> Result<
            std::collections::BTreeMap<String, crate::scorer::ScoreResult>,
            crate::scorer::ScorerError,
        > {
            let text = std::fs::read_to_string(creature_dir.join("baseline.json")).unwrap();
            let value: serde_json::Value = serde_json::from_str(&text).unwrap();
            let neurons = value["neurons"].as_array().unwrap().len() as f64;
            let mut inner = ScriptedScorer::ok(0.5 + self.per_neuron * neurons, 0.1);
            inner.record_count = 0;
            inner.score_directory(creature_dir, _training_dir, _mode)
        }

        fn identity(&self) -> String {
            "neuron-count".into()
        }
    }

    #[test]
    fn a_compacted_creature_that_scores_lower_is_not_adopted() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = tagged_identity_chain(tmp.path());
        let cfg = cleanup_config(creature, train, tmp.path().join("out"), true);
        // 3 neurons score 0.65, the compacted 2 neurons score 0.6.
        let run = establish_run(&cfg, &NeuronCountScorer { per_neuron: 0.05 }).unwrap();

        let report = run.exact_cleanup.expect("the pre-pass reports");
        assert!(!report.changed);
        assert_eq!(report.growth_units_saved, 0.0);
        assert!(
            report.rejected.iter().any(|r| r.contains("below")),
            "{:?}",
            report.rejected
        );
        assert!(
            (run.baseline.score - 0.65).abs() <= 1e-9,
            "{}",
            run.baseline.score
        );
        let filed: crate::canonical::CleanupReport = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join(EXACT_CLEANUP_FILE)).unwrap(),
        )
        .unwrap();
        assert_eq!(filed, report);
        let best: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(best["neurons"].as_array().unwrap().len(), 3);
        let journal =
            std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap_or_default();
        assert!(!journal.contains("exactCleanup"), "{journal}");
        let recorded: crate::baseline::AuthoritativeBaseline = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join("workspace/baseline.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            recorded.score, run.baseline.score,
            "the original's record stands"
        );
    }

    /// A cohort-mode scorer for [`NeuronCountScorer`]: its cohort-mode score
    /// prefers fewer neurons and its ordinary score prefers more, so a compacted
    /// creature wins on the first and loses on the second (Issue #310).
    struct CohortNeuronCount {
        ordinary: bool,
    }

    impl crate::scorer::DirectoryScorer for CohortNeuronCount {
        fn score_directory(
            &self,
            creature_dir: &std::path::Path,
            training_dir: &std::path::Path,
            mode: crate::scorer::ScorerMode,
        ) -> Result<
            std::collections::BTreeMap<String, crate::scorer::ScoreResult>,
            crate::scorer::ScorerError,
        > {
            let per_neuron = if self.ordinary { 0.05 } else { -0.05 };
            NeuronCountScorer { per_neuron }.score_directory(creature_dir, training_dir, mode)
        }

        fn identity(&self) -> String {
            "cohort-neuron-count".into()
        }

        fn without_cohort(&self) -> Option<Box<dyn crate::scorer::DirectoryScorer>> {
            (!self.ordinary).then(|| {
                Box::new(CohortNeuronCount { ordinary: true })
                    as Box<dyn crate::scorer::DirectoryScorer>
            })
        }
    }

    /// Issue #310: the pre-pass may publish the compacted creature, so it is
    /// judged by the ordinary scorer, never by cohort-mode scores alone.
    #[test]
    fn the_pre_pass_judges_the_compacted_creature_by_the_ordinary_scorer() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = tagged_identity_chain(tmp.path());
        let cfg = cleanup_config(creature, train, tmp.path().join("out"), true);
        // Cohort-mode scores would keep the 2-neuron creature (0.4 > 0.35); the
        // ordinary scores reject it (0.6 < 0.65).
        let run = establish_run(&cfg, &CohortNeuronCount { ordinary: false }).unwrap();

        let report = run.exact_cleanup.expect("the pre-pass reports");
        assert!(!report.changed);
        assert!(
            report.rejected.iter().any(|r| r.contains("below")),
            "{:?}",
            report.rejected
        );
        assert!(
            (run.baseline.score - 0.65).abs() <= 1e-9,
            "the baseline is the ordinary score: {}",
            run.baseline.score
        );
        let filed: crate::canonical::CleanupReport = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join(EXACT_CLEANUP_FILE)).unwrap(),
        )
        .unwrap();
        assert_eq!(filed, report);
        let best: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(best["neurons"].as_array().unwrap().len(), 3);
    }

    /// Fails to score any creature with fewer neurons than `original`.
    struct FailsOnCompacted {
        original: usize,
    }

    impl crate::scorer::DirectoryScorer for FailsOnCompacted {
        fn score_directory(
            &self,
            creature_dir: &std::path::Path,
            training_dir: &std::path::Path,
            mode: crate::scorer::ScorerMode,
        ) -> Result<
            std::collections::BTreeMap<String, crate::scorer::ScoreResult>,
            crate::scorer::ScorerError,
        > {
            let text = std::fs::read_to_string(creature_dir.join("baseline.json")).unwrap();
            let value: serde_json::Value = serde_json::from_str(&text).unwrap();
            if value["neurons"].as_array().unwrap().len() < self.original {
                return Err(crate::scorer::ScorerError::Failed {
                    status: "exit 1".into(),
                    stderr: "scripted failure on the compacted creature".into(),
                });
            }
            let mut inner = ScriptedScorer::ok(0.5, 0.1);
            inner.record_count = 0;
            inner.score_directory(creature_dir, training_dir, mode)
        }

        fn identity(&self) -> String {
            "fails-on-compacted".into()
        }
    }

    #[test]
    fn a_compacted_creature_that_fails_to_score_keeps_the_original() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = tagged_identity_chain(tmp.path());
        let cfg = cleanup_config(creature, train, tmp.path().join("out"), true);
        let run = establish_run(&cfg, &FailsOnCompacted { original: 3 }).unwrap();

        let report = run.exact_cleanup.expect("the pre-pass reports");
        assert!(!report.changed);
        assert!(
            report
                .rejected
                .iter()
                .any(|r| r.contains("scoring the compacted creature failed")),
            "{:?}",
            report.rejected
        );
        let best: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(best["neurons"].as_array().unwrap().len(), 3);
        let journal =
            std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap_or_default();
        assert!(!journal.contains("exactCleanup"), "{journal}");
    }

    #[test]
    fn a_compacted_creature_that_scores_higher_is_adopted() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = tagged_identity_chain(tmp.path());
        let cfg = cleanup_config(creature, train, tmp.path().join("out"), true);
        let run = establish_run(&cfg, &NeuronCountScorer { per_neuron: -0.05 }).unwrap();
        assert!(run.exact_cleanup.expect("reports").changed);
        assert!(
            (run.baseline.score - 0.4).abs() <= 1e-9,
            "{}",
            run.baseline.score
        );
    }

    #[test]
    fn no_exact_cleanup_leaves_the_structure_for_the_sweep() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = tagged_identity_chain(tmp.path());
        let cfg = cleanup_config(creature, train, tmp.path().join("out"), false);
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.9, 0.1)).unwrap();
        assert!(run.exact_cleanup.is_none());
        assert!(!cfg.output_dir.join(EXACT_CLEANUP_FILE).exists());
        let best: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(best["neurons"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn an_already_canonical_incumbent_reports_and_changes_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = OckhamConfig {
            exact_cleanup: true,
            ..config(tmp.path())
        };
        let source = std::fs::read(&cfg.creature).unwrap();
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.9, 0.1)).unwrap();
        let report = run.exact_cleanup.expect("the pre-pass still reports");
        assert!(!report.changed);
        assert_eq!(report.growth_units_saved, 0.0);
        // "Already canonical" is a finding, so the report is still filed.
        let filed: crate::canonical::CleanupReport = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join(EXACT_CLEANUP_FILE)).unwrap(),
        )
        .unwrap();
        assert_eq!(filed, report);
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(
            !journal.contains("exactCleanup"),
            "a pass that removed nothing journals nothing: {journal}"
        );
        let counted = CountingScorer::new(0.9, 0.1);
        let cfg = OckhamConfig {
            max_experiments: Some(0),
            ..cfg
        };
        let off = OckhamConfig {
            exact_cleanup: false,
            output_dir: tmp.path().join("off"),
            ..cfg.clone()
        };
        establish_run(&off, &counted).unwrap();
        let on = CountingScorer::new(0.9, 0.1);
        let again = OckhamConfig {
            output_dir: tmp.path().join("again"),
            ..cfg.clone()
        };
        establish_run(&again, &on).unwrap();
        assert_eq!(
            on.calls.get(),
            counted.calls.get(),
            "no change, no extra score"
        );
        assert_eq!(
            std::fs::read(cfg.output_dir.join("best.json")).unwrap(),
            source,
            "an untouched creature is published byte for byte"
        );
    }

    /// Store pointed at the screen records a run under `train` would have filed.
    fn screens_store(learnings_dir: &std::path::Path, train: &std::path::Path) -> LearningsStore {
        let corpus = crate::corpus::corpus_info(train, &TrainingDataConfig::new(1, 1)).unwrap();
        LearningsStore::new(learnings_dir, corpus.identity, "t".into())
    }

    fn screened_uuids(store: &LearningsStore) -> Vec<String> {
        let mut uuids: Vec<String> = store
            .load_screens()
            .unwrap()
            .into_iter()
            .map(|s| s.uuid)
            .collect();
        uuids.sort();
        uuids
    }

    /// Replaces `max_accepts_still_stops_new_discoveries` (Issue #96): the cap
    /// is gone, so an accept restarts the sweep instead of ending the search —
    /// both hidden neurons are cut in the one run.
    #[test]
    fn an_accept_keeps_the_search_going() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(8),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert!(run.accepts > 1, "accepts={}", run.accepts);
        assert_eq!(
            run.stop_reason, "no-hidden",
            "the search runs on until the creature has nothing left to cut — \
             every edge is cuttable through the shared engine now (#182), so \
             the walk ends by running out of visits rather than by being \
             refused one"
        );
    }

    #[test]
    fn replay_applies_every_known_win() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let td = TrainingDataConfig::new(1, 1);
        let corpus = crate::corpus::corpus_info(&train, &td).unwrap();
        let store = LearningsStore::new(&learnings_dir, corpus.identity.clone(), "t".into());
        for (uuid, secs) in [("h_b", 20u64), ("h_a", 10)] {
            store
                .append(&crate::learnings::Learning {
                    version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: uuid.into(),
                    kind: "identity".into(),
                    outcome: Outcome::Accepted,
                    unix_secs: secs,
                    host: "t".into(),
                    full_delta: None,
                    group: None,
                })
                .unwrap();
        }
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(8),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert_eq!(run.accepts, 1, "accepts={}", run.accepts);
        assert_eq!(run.stop_reason, "replay-accepts");
        let best = std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap();
        assert!(best.contains("replay-bundle"), "{best}");
        assert!(!best.contains("h_a"), "{best}");
        assert!(!best.contains("h_b"), "{best}");
    }

    /// A frozen hidden neuron and its synapses survive an accepting run, while
    /// its unfrozen sibling is pruned (Issue #328).
    #[test]
    fn frozen_hidden_neuron_survives_an_accepting_run() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let mut c =
            neat_core::parse_creature_json(&std::fs::read_to_string(&creature).unwrap()).unwrap();
        for n in c.neurons.iter_mut().filter(|n| n.uuid == "h_a") {
            n.frozen = Some(true);
        }
        for s in c
            .synapses
            .iter_mut()
            .filter(|s| s.from_uuid == "h_a" || s.to_uuid == "h_a")
        {
            s.frozen = Some(true);
        }
        std::fs::write(&creature, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(8),
            seed: Some(1),
            candidates: 8,
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert!(run.accepts >= 1, "accepts={}", run.accepts);
        let best: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        let neurons = best["neurons"].as_array().unwrap();
        assert!(neurons.iter().all(|n| n["uuid"] != "h_b"), "{best}");
        let h_a = neurons
            .iter()
            .find(|n| n["uuid"] == "h_a")
            .unwrap_or_else(|| panic!("h_a was removed: {best}"));
        assert_eq!(h_a["frozen"], true, "{best}");
        assert_eq!(h_a["type"], "hidden", "{best}");
        assert_eq!(h_a["squash"], "IDENTITY", "{best}");
        assert_eq!(h_a["bias"].as_f64(), Some(0.0), "{best}");
        let synapses = best["synapses"].as_array().unwrap();
        let touching: Vec<_> = c
            .synapses
            .iter()
            .filter(|s| s.from_uuid == "h_a" || s.to_uuid == "h_a")
            .collect();
        assert_eq!(touching.len(), 2);
        for s in touching {
            let kept = synapses
                .iter()
                .find(|v| {
                    v["fromUUID"] == s.from_uuid.as_str() && v["toUUID"] == s.to_uuid.as_str()
                })
                .unwrap_or_else(|| panic!("{} -> {} removed: {best}", s.from_uuid, s.to_uuid));
            assert_eq!(kept["weight"].as_f64(), Some(s.weight), "{best}");
            assert_eq!(kept["frozen"], true, "{best}");
        }
    }

    /// Core's `simplifyLargeWeights` rescales a frozen ABSOLUTE neuron's bias,
    /// which core's frozen check admits. The pre-pass keeps the original and
    /// the run carries on, rather than failing (Issue #328).
    #[test]
    fn a_compaction_that_moves_a_frozen_bias_keeps_the_original_and_the_run_goes_on() {
        use crate::fixtures::{neuron, synapse};
        let tmp = tempfile::tempdir().unwrap();
        let mut h = neuron("hidden", "h", 1.0e6, Some("ABSOLUTE"));
        h.frozen = Some(true);
        let c = crate::fixtures::creature(
            1,
            1,
            vec![h, neuron("output", "output-0", 0.0, Some("IDENTITY"))],
            vec![
                synapse("input-0", "h", 1.0e6),
                synapse("h", "output-0", 1.0e-6),
            ],
        );
        let creature = tmp.path().join("creature.json");
        std::fs::write(&creature, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let train = tmp.path().join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        let cfg = cleanup_config(creature, train, tmp.path().join("out"), true);

        let run = establish_run(&cfg, &ScriptedScorer::ok(0.9, 0.1)).unwrap();

        let report = run.exact_cleanup.expect("the pre-pass reports");
        assert!(!report.changed, "{}", report.summary());
        assert_eq!(report.rejected.len(), 1, "{:?}", report.rejected);
        assert!(
            report.rejected[0].contains("frozen neuron `h` bias moved from 1000000 to"),
            "{:?}",
            report.rejected
        );
        let filed: crate::canonical::CleanupReport = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join(EXACT_CLEANUP_FILE)).unwrap(),
        )
        .unwrap();
        assert_eq!(filed, report);
        let best: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        let kept = best["neurons"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["uuid"] == "h")
            .unwrap_or_else(|| panic!("h was removed: {best}"));
        assert_eq!(kept["bias"].as_f64(), Some(1.0e6), "{best}");
        assert_eq!(kept["frozen"], true, "{best}");
        let weights: Vec<_> = best["synapses"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["weight"].as_f64().unwrap())
            .collect();
        assert_eq!(weights, vec![1.0e6, 1.0e-6], "{best}");
    }

    /// `input-0 → a1 → a2 → output-0`, beside a lone `z → output-0`, on disk
    /// with a training corpus (Issue #108).
    fn chain_paths(tmp: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
        let creature = tmp.join("creature.json");
        let c = crate::fixtures::creature(
            1,
            1,
            vec![
                crate::fixtures::neuron("hidden", "a1", 0.0, Some("TANH")),
                crate::fixtures::neuron("hidden", "a2", 0.0, Some("TANH")),
                crate::fixtures::neuron("hidden", "z", 0.0, Some("TANH")),
                crate::fixtures::neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                crate::fixtures::synapse("input-0", "a1", 1.0),
                crate::fixtures::synapse("a1", "a2", 1.0),
                crate::fixtures::synapse("a2", "output-0", 0.01),
                crate::fixtures::synapse("input-0", "z", 1.0),
                crate::fixtures::synapse("z", "output-0", 1.0),
            ],
        );
        std::fs::write(&creature, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let train = tmp.join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        (creature, train)
    }

    /// Issue #108: a chain whose members are all standing individual failures
    /// is exactly the dead wood one-neuron-at-a-time screening cannot reach.
    /// The group is proposed anyway, scored as a group, accepted by the full
    /// corpus, and filed with the membership replay needs.
    #[test]
    fn a_group_cut_the_single_neuron_sweep_cannot_reach_is_accepted_and_filed() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = chain_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let corpus = crate::corpus::corpus_info(&train, &TrainingDataConfig::new(1, 1)).unwrap();
        let store = LearningsStore::new(&learnings_dir, corpus.identity.clone(), "t".into());
        // Fresh individual rejections: the sweep skips all three as known
        // failures, so the only candidate left to propose is the group.
        for uuid in ["a1", "a2", "z"] {
            store
                .append(&crate::learnings::Learning {
                    version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: uuid.into(),
                    kind: "ablation".into(),
                    outcome: Outcome::Rejected,
                    unix_secs: crate::incumbent::now_unix(),
                    host: "t".into(),
                    full_delta: None,
                    group: None,
                })
                .unwrap();
        }
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            group_cuts: true,
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.90),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert_eq!(run.accepts, 1, "stop={}", run.stop_reason);

        let journal_path = cfg.output_dir.join("experiments.jsonl");
        let journal = std::fs::read_to_string(&journal_path).unwrap();
        assert!(journal.contains(r#""groups":1"#), "{journal}");
        assert!(journal.contains(r#""kind":"group""#), "{journal}");

        // The accepted creature lost the chain's hidden neurons and kept the
        // neuron that was never in the group. `a1` is gone outright; `a2` lost
        // its only source with it, so core folded it into the constant support
        // its average contribution is worth (#182) rather than leaving a hidden
        // neuron with nothing to sum.
        let best = std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap();
        let best_creature: neat_core::CreatureExport = serde_json::from_str(&best).unwrap();
        let hidden: Vec<&str> = best_creature
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "hidden")
            .map(|n| n.uuid.as_str())
            .collect();
        assert_eq!(hidden, vec!["z"], "{best}");
        assert!(!best.contains("\"a1\""), "{best}");

        // Both members carry the whole membership, so replay can rebuild it.
        let filed: Vec<crate::learnings::Learning> = store
            .load()
            .unwrap()
            .into_iter()
            .filter(|l| l.outcome == Outcome::Accepted)
            .collect();
        assert_eq!(filed.len(), 2, "{filed:?}");
        for learning in &filed {
            assert_eq!(learning.kind, "group");
            assert_eq!(
                learning.group.as_deref(),
                Some(&["a1".to_string(), "a2".to_string()][..]),
                "{learning:?}"
            );
        }

        // A group screen is not coverage of its members: no screen record
        // claims either neuron was checked on its own by this cohort.
        assert!(
            store
                .load_screens()
                .unwrap()
                .iter()
                .all(|s| s.kind != "group"),
            "a group must file no per-neuron screen record"
        );

        let report = crate::report::summarise(&[&journal_path]).unwrap();
        assert_eq!(report.group_accepts, 1);
        assert_eq!(report.group_cuts_accepted, 2);
        assert_eq!(report.group_hidden_removed, 2);
        assert!(report.group_growth_units_removed > 0.0);
        assert_eq!(
            report.group_growth_units_per_accept,
            Some(report.group_growth_units_removed)
        );
    }

    /// Issue #108: a later run rebuilds an accepted neighbourhood from the
    /// membership its members recorded, even though each member's own latest
    /// verdict says the cut loses on its own — which is the whole reason the
    /// group was proposed. Without the membership the plan is unreconstructable
    /// and the fleet forgets a win it has already paid for.
    #[test]
    fn a_recorded_group_is_replayed_as_a_group_by_a_later_run() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = chain_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let corpus = crate::corpus::corpus_info(&train, &TrainingDataConfig::new(1, 1)).unwrap();
        let store = LearningsStore::new(&learnings_dir, corpus.identity.clone(), "t".into());
        let now = crate::incumbent::now_unix();
        for uuid in ["a1", "a2"] {
            // The group that was accepted, then a fresher verdict rejecting the
            // same neuron on its own.
            store
                .append(&crate::learnings::Learning {
                    version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: uuid.into(),
                    kind: "group".into(),
                    outcome: Outcome::Accepted,
                    unix_secs: now - 100,
                    host: "t".into(),
                    full_delta: None,
                    group: Some(vec!["a1".into(), "a2".into()]),
                })
                .unwrap();
            store
                .append(&crate::learnings::Learning {
                    version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: uuid.into(),
                    kind: "ablation".into(),
                    outcome: Outcome::Rejected,
                    unix_secs: now,
                    host: "t".into(),
                    full_delta: Some(-0.2),
                    group: None,
                })
                .unwrap();
        }
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            group_cuts: true,
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.90),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert_eq!(run.accepts, 1, "stop={}", run.stop_reason);
        assert_eq!(run.stop_reason, "replay-accepts");
        // `a1` is gone outright, and `a2` — which lost its only source with it
        // — is the constant support core folded it into rather than a hidden
        // neuron with nothing to sum (#182).
        let best = std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap();
        let best_creature: neat_core::CreatureExport = serde_json::from_str(&best).unwrap();
        assert!(!best.contains("\"a1\""), "{best}");
        assert!(
            !best_creature
                .neurons
                .iter()
                .any(|n| n.neuron_type == "hidden" && n.uuid == "a2"),
            "{best}"
        );
    }

    /// Issue #108: a replayed group the corpus now rejects must be filed as
    /// rejected, or `confirmed_groups` hands the same plan back on every pass
    /// and the run re-scores it until the deadline. The single-cut path
    /// converges for exactly this reason.
    #[test]
    fn a_replayed_group_the_corpus_rejects_is_filed_and_not_offered_again() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = chain_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let corpus = crate::corpus::corpus_info(&train, &TrainingDataConfig::new(1, 1)).unwrap();
        let store = LearningsStore::new(&learnings_dir, corpus.identity.clone(), "t".into());
        for uuid in ["a1", "a2"] {
            store
                .append(&crate::learnings::Learning {
                    version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: uuid.into(),
                    kind: "group".into(),
                    outcome: Outcome::Accepted,
                    unix_secs: crate::incumbent::now_unix() - 100,
                    host: "t".into(),
                    full_delta: None,
                    group: Some(vec!["a1".into(), "a2".into()]),
                })
                .unwrap();
        }
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(3),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            group_cuts: true,
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.10),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert_eq!(run.accepts, 0, "nothing beats the incumbent here");
        let filed = store.load().unwrap();
        let group_verdicts: Vec<&crate::learnings::Learning> =
            filed.iter().filter(|l| l.group.is_some()).collect();
        assert!(
            group_verdicts
                .iter()
                .any(|l| l.outcome == Outcome::Rejected),
            "the rejected group must be recorded: {group_verdicts:?}"
        );
        // And with that record filed, the plan is no longer offered.
        let incumbent = Incumbent::load(&cfg.creature).unwrap();
        assert!(
            crate::learnings::confirmed_groups(&filed, &incumbent.creature, cfg.min_improvement)
                .is_empty()
        );
    }

    /// Issue #108: a group's verdict is about the neighbourhood, so it must
    /// never become a training row about one of its neurons — the ranker would
    /// learn that a neuron the scorer never judged alone is a confirmed cut.
    #[test]
    fn a_group_verdict_never_becomes_a_per_neuron_training_row() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = chain_paths(tmp.path());
        let log = tmp.path().join("candidates.jsonl");
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            candidate_log: Some(log.clone()),
            group_cuts: true,
            ..test_defaults()
        };
        // Every candidate loses, so the cohort is judged without an accept
        // rewriting the incumbent underneath the log.
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.40),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        establish_run(&cfg, &scorer).unwrap();
        let records = crate::telemetry::load(&log).unwrap();
        assert!(!records.is_empty(), "the judged individuals must be logged");
        assert!(
            records.iter().all(|r| r.kind != "group"),
            "a group cut names no single neuron: {records:?}"
        );
        // Every logged uuid was scored on its own, so its delta is its own.
        assert!(records.iter().all(|r| r.full_delta.is_some()));
    }

    /// A control run must stay a control run: without the flag no group
    /// candidate is built, scored or counted (Issue #108).
    #[test]
    fn without_the_flag_a_run_proposes_no_group_at_all() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = chain_paths(tmp.path());
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.40),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        establish_run(&cfg, &scorer).unwrap();
        let journal_path = cfg.output_dir.join("experiments.jsonl");
        let journal = std::fs::read_to_string(&journal_path).unwrap();
        assert!(!journal.contains(r#""kind":"group""#), "{journal}");
        assert!(journal.contains(r#""groups":0"#), "{journal}");
        assert_eq!(
            crate::report::summarise(&[&journal_path])
                .unwrap()
                .group_accepts,
            0
        );
    }

    /// Add a GRQ-style tag to each named neuron of a creature file.
    fn tag_neurons(creature: &std::path::Path, uuids: &[&str]) {
        let mut v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(creature).unwrap()).unwrap();
        for n in v["neurons"].as_array_mut().unwrap() {
            let uuid = n["uuid"].as_str().unwrap_or_default().to_string();
            if uuids.contains(&uuid.as_str()) {
                n.as_object_mut().unwrap().insert(
                    "tags".into(),
                    serde_json::json!([{"name":"discovered","value":uuid}]),
                );
            }
        }
        std::fs::write(creature, serde_json::to_string_pretty(&v).unwrap()).unwrap();
    }

    /// Replaces `replay_leaves_tagged_source_neurons_in_place`: #63 reverses
    /// #26, so a confirmed win on a tagged uuid replays like any other.
    #[test]
    fn replay_cuts_a_confirmed_win_on_a_tagged_neuron() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        tag_neurons(&creature, &["h_a"]);
        let learnings_dir = tmp.path().join("learnings");
        let td = TrainingDataConfig::new(1, 1);
        let corpus = crate::corpus::corpus_info(&train, &td).unwrap();
        let store = LearningsStore::new(&learnings_dir, corpus.identity.clone(), "t".into());
        store
            .append(&crate::learnings::Learning {
                version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                scan_block_records: None,
                uuid: "h_a".into(),
                kind: "identity".into(),
                outcome: Outcome::Accepted,
                unix_secs: 10,
                host: "t".into(),
                full_delta: None,
                group: None,
            })
            .unwrap();
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(4),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert_eq!(run.stop_reason, "replay-accepts");
        let best = std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap();
        assert!(
            !best.contains("h_a"),
            "a tagged known win must be replayable: {best}"
        );
        assert!(
            !best.contains("discovered"),
            "the cut neuron's tag must not survive it: {best}"
        );
    }

    #[test]
    fn a_tagged_hidden_neuron_that_improves_the_score_is_proposed_screened_and_accepted() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        tag_neurons(&creature, &["h_a", "h_b"]);
        let learnings_dir = tmp.path().join("learnings");
        let cfg = OckhamConfig {
            creature,
            training_data: train.clone(),
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(4),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: Some(0.5),
            learnings_dir: Some(learnings_dir.clone()),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert!(
            run.accepts >= 1,
            "a tagged neuron must be acceptable; accepts={} stop={}",
            run.accepts,
            run.stop_reason
        );
        // Screened: every tagged candidate the batch scored left a screen record.
        let store = screens_store(&learnings_dir, &train);
        let store_records = store.load_screens().unwrap();
        let screened = screened_uuids(&store);
        for uuid in ["h_a", "h_b"] {
            assert!(
                screened.iter().any(|s| s == uuid),
                "{uuid} must reach the screen: {screened:?}"
            );
        }
        // Proposed: the batch emitted both tagged neurons beside every edge
        // visit out of them (#138), and nothing was skipped — an edge out of
        // `input-0` is a candidate the shared engine builds now (#182).
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(
            journal.contains(r#""candidates":6,"skipped":0"#),
            "both tagged neurons must be proposed: {journal}"
        );
        assert!(
            !store_records
                .iter()
                .any(|r| r.kind == crate::learnings::SCREEN_KIND_SKIPPED),
            "nothing this creature carries is refused: {store_records:?}"
        );
        let best = std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap();
        assert!(
            !best.contains("h_a") || !best.contains("h_b"),
            "a tagged neuron must have been cut: {best}"
        );
    }

    /// Issue #106: a cut is ranked on a topology-only prediction, so the run
    /// has to record what that prediction was worth once the scorer accepted
    /// it. Without the record the ranking signal can drift from the structure
    /// the razor really removes and nothing says so.
    #[test]
    fn an_accepted_cut_journals_the_estimated_cascade_beside_the_actual_saving() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(2),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            ordering: crate::ordering::Ordering::CascadeSaving,
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert!(run.accepts >= 1, "stop={}", run.stop_reason);
        let journal_path = cfg.output_dir.join("experiments.jsonl");
        let journal = std::fs::read_to_string(&journal_path).unwrap();
        assert!(journal.contains(r#""record":"cascade""#), "{journal}");
        assert!(journal.contains("estimated_growth_units"), "{journal}");
        let report = crate::report::summarise(&[&journal_path]).unwrap();
        let estimated = report
            .cascade_estimated_growth_units
            .expect("an accept must record its estimate");
        let actual = report
            .cascade_actual_growth_units
            .expect("an accept must record what it removed");
        assert!(estimated > 0.0 && actual > 0.0, "{estimated} vs {actual}");
        // Under `1.0` because the winner was an exact IDENTITY collapse: it
        // rewires `input-0 → output-0` where the topology dry-run predicted
        // both synapses would go. Recording the difference is the point — the
        // estimate ranks candidates, it does not describe the transform the
        // scorer ends up accepting.
        let ratio = report.cascade_estimate_ratio.expect("estimate and actual");
        assert!(ratio > 0.5 && ratio <= 1.0, "{ratio}: {journal}");
    }

    /// Issue #107: the learned ranker is only as good as the rows it is fitted
    /// from, so a run must record one per candidate the scorer actually judged.
    #[test]
    fn a_candidate_log_records_the_features_and_the_verdict_of_every_judged_candidate() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let log = tmp.path().join("telemetry").join("candidates.jsonl");
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(2),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            ordering: crate::ordering::Ordering::Composite,
            candidate_log: Some(log.clone()),
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert!(run.accepts >= 1, "stop={}", run.stop_reason);
        let records = crate::telemetry::load(&log).unwrap();
        assert!(
            !records.is_empty(),
            "the run judged candidates but logged none"
        );
        let accepted: Vec<_> = records
            .iter()
            .filter(|r| r.outcome == crate::telemetry::CandidateOutcome::Accepted)
            .collect();
        assert_eq!(
            accepted.len(),
            run.accepts as usize,
            "one accepted row per accept: {records:?}"
        );
        let win = accepted[0];
        assert!(win.full_delta.unwrap() > 0.0, "{win:?}");
        assert!(
            win.growth_units_removed > 0.0,
            "an accepted cut removed structure: {win:?}"
        );
        assert!(win.is_win(cfg.min_improvement));
        assert_eq!(win.ordering, "composite");
        assert_eq!(win.seed, 1);
        for name in crate::features::FEATURE_NAMES {
            assert!(win.features.contains_key(*name), "missing {name}: {win:?}");
        }
        // Every row is trainable against the current schema.
        let (rows, skipped) = crate::telemetry::training_rows(&records, cfg.min_improvement);
        assert_eq!(skipped, 0);
        assert_eq!(rows.len(), records.len());
    }

    /// A candidate the sampled screen threw out is training data too: it is the
    /// only evidence the ranker gets about what does *not* work.
    #[test]
    fn a_screened_out_candidate_is_logged_with_its_sampled_delta() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let log = tmp.path().join("candidates.jsonl");
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: Some(0.5),
            candidate_log: Some(log.clone()),
            ..test_defaults()
        };
        // Candidates that never beat the incumbent: every one is screened out.
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.10),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        establish_run(&cfg, &scorer).unwrap();
        let records = crate::telemetry::load(&log).unwrap();
        assert!(
            !records.is_empty(),
            "screened-out candidates must be logged"
        );
        assert!(
            records
                .iter()
                .all(|r| r.outcome == crate::telemetry::CandidateOutcome::ScreenedOut),
            "{records:?}"
        );
        let row = &records[0];
        assert!(row.sample_delta.unwrap() < 0.0, "{row:?}");
        assert!(
            row.full_delta.is_none(),
            "nothing was fully scored: {row:?}"
        );
        assert_eq!(row.growth_units_removed, 0.0);
        assert!(!row.is_win(cfg.min_improvement));
    }

    /// The candidate log is evidence about the search, not part of it: a log
    /// that cannot be written warns and the run keeps pruning (#107).
    #[test]
    fn an_unwritable_candidate_log_warns_without_stopping_the_run() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        // A file where the log's parent directory should be.
        let blocker = tmp.path().join("blocked");
        std::fs::write(&blocker, "not a directory").unwrap();
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(2),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            candidate_log: Some(blocker.join("candidates.jsonl")),
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert!(run.accepts >= 1, "stop={}", run.stop_reason);
        assert!(
            !blocker.is_dir(),
            "the run must not have created the log directory"
        );
    }

    /// A run that asked to be ranked by a model must stop when the model is
    /// missing, never rank by something else and say nothing (#107).
    #[test]
    fn a_learned_run_without_a_readable_model_stops_rather_than_ranking_by_something_else() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            screen_sample_rate: None,
            ordering: crate::ordering::Ordering::Learned,
            ordering_model: Some(tmp.path().join("absent-model.json")),
            ..test_defaults()
        };
        let scorer = ScriptedScorer::ok(0.50, 0.50);
        let err = establish_run(&cfg, &scorer).unwrap_err();
        assert!(err.contains("absent-model.json"), "{err}");
    }

    #[test]
    fn the_named_ordering_reaches_the_journal_and_the_report() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(4),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            ordering: crate::ordering::Ordering::LowVariance,
            ordering_random_quota: 0.25,
            ..test_defaults()
        };
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_eq!(run.accepts, 0, "a flat scorer must not accept anything");
        let journal_path = cfg.output_dir.join("experiments.jsonl");
        let journal = std::fs::read_to_string(&journal_path).unwrap();
        assert!(
            journal.contains("\"ordering\":\"low-variance\""),
            "{journal}"
        );
        let report = crate::report::summarise(&[&journal_path]).unwrap();
        assert_eq!(
            report.ordering,
            Some(crate::ordering::Ordering::LowVariance)
        );
        assert_eq!(report.ordering_random_quota, Some(0.25));
        assert_eq!(report.seed, Some(1));
        assert!(report.elapsed_ms.is_some());
        assert_eq!(report.first_win_ms, None, "no win, so no time-to-first-win");
    }

    #[test]
    fn every_screened_candidate_is_filed_across_two_batches() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let learnings_dir = tmp.path().join("learnings");
        let cfg = OckhamConfig {
            creature,
            training_data: train.clone(),
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(2),
            seed: Some(1),
            candidates: 2,
            learnings_dir: Some(learnings_dir.clone()),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        // Flat scorer: every candidate loses the screen, and losers are the
        // bulk of coverage.
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_eq!(run.accepts, 0, "a flat scorer must not accept anything");

        let store = screens_store(&learnings_dir, &train);
        let records = store.load_screens().unwrap();
        // Two batches of two candidates, and nothing walked past: every visit
        // is a candidate the shared engine builds (#182), so every visit the
        // run made leaves exactly one record.
        assert_eq!(
            records.len(),
            4,
            "one record per visit made, no duplicates: {records:?}"
        );
        let mut uuids: Vec<&str> = records.iter().map(|r| r.uuid.as_str()).collect();
        uuids.sort_unstable();
        uuids.dedup();
        assert_eq!(uuids.len(), records.len(), "no visit is filed twice");
        assert!(
            records
                .iter()
                .all(|r| r.outcome == crate::learnings::ScreenOutcomeKind::Loser),
            "a flat scorer makes every scored candidate a loser: {records:?}"
        );

        let journal_path = cfg.output_dir.join("experiments.jsonl");
        let journal = std::fs::read_to_string(&journal_path).unwrap();
        assert_eq!(
            journal.matches(r#""record":"screened""#).count(),
            2,
            "one screened record per batch: {journal}"
        );
        let report = crate::report::summarise(&[&journal_path]).unwrap();
        assert_eq!(report.screened, 4);
    }

    /// Seed an already-screened record for every **edge** of a
    /// [`hidden_paths`] fixture, dated `unix_secs`.
    ///
    /// Since Issue #182 an edge is an ordinary candidate, so a test about
    /// which *neuron* the walk reaches first has to say that the edge half of
    /// the pool is already checked — otherwise the unchecked-first ordering is
    /// answering a different question.
    fn seed_synapse_screens(store: &LearningsStore, uuids: &[&str], unix_secs: u64) {
        // Every edge visit, bare deletions included (Issue #309).
        for key in crate::sweep::edge_visits(&hidden_creature(uuids)) {
            store
                .append_screen(&Screened {
                    blocked_reason: Default::default(),
                    version: crate::learnings::SCREENS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: key,
                    kind: "synapse".into(),
                    outcome: ScreenOutcomeKind::Loser,
                    unix_secs,
                    host: "t".into(),
                    corpus_identity: Some(store.corpus_identity().to_string()),
                })
                .unwrap();
        }
    }

    /// Seed one already-screened record per uuid, dated `unix_secs`.
    ///
    /// Filed under the store's own corpus identity: since #100 coverage counts
    /// the epoch of the corpus in hand, so a fixture naming another corpus
    /// would be read as history and seed no coverage at all.
    fn seed_screens(store: &LearningsStore, uuids: &[(&str, u64)]) {
        for (uuid, unix_secs) in uuids {
            store
                .append_screen(&Screened {
                    blocked_reason: Default::default(),
                    version: crate::learnings::SCREENS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: (*uuid).into(),
                    kind: "identity".into(),
                    outcome: ScreenOutcomeKind::Loser,
                    unix_secs: *unix_secs,
                    host: "t".into(),
                    corpus_identity: Some(store.corpus_identity().to_string()),
                })
                .unwrap();
        }
    }

    /// UUIDs screened after `unix_secs` — i.e. by the run, not the fixture.
    fn screened_this_run(store: &LearningsStore, after: u64) -> Vec<String> {
        let mut uuids: Vec<String> = store
            .load_screens()
            .unwrap()
            .into_iter()
            .filter(|s| s.unix_secs > after)
            .map(|s| s.uuid)
            .collect();
        uuids.sort();
        uuids
    }

    fn unchecked_first_cfg(
        creature: std::path::PathBuf,
        train: std::path::PathBuf,
        out: std::path::PathBuf,
        learnings_dir: std::path::PathBuf,
        unchecked_first: Option<bool>,
    ) -> OckhamConfig {
        OckhamConfig {
            creature,
            training_data: train,
            output_dir: out,
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 2,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            unchecked_first,
            ..test_defaults()
        }
    }

    #[test]
    fn the_run_screens_never_checked_neurons_before_stale_ones() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_screens(&store, &[("h_a", 10), ("h_b", 20)]);

        let mut cfg = unchecked_first_cfg(
            creature,
            train.clone(),
            tmp.path().join("out"),
            learnings_dir,
            None,
        );
        // Issue #316: a two-visit batch now takes one strategy slot and one age
        // slot, so h_c is no longer guaranteed a place in it. A batch that spans
        // the whole unchecked block (10 visits) keeps the claim: every unchecked
        // visit, h_c included, is screened before h_a or h_b are revisited.
        cfg.candidates = 10;
        assert!(cfg.unchecked_first_enabled(), "--learnings-dir turns it on");
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        let screened = screened_this_run(&store, 20);
        assert!(
            !screened.iter().any(|v| v == "h_a" || v == "h_b"),
            "the one batch must advance coverage, not re-screen h_a/h_b: {screened:?}"
        );
        assert!(
            screened.iter().any(|v| v == "h_c"),
            "a never-screened neuron leads the walk: {screened:?}"
        );
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(journal.contains(r#""unchecked_first":true"#), "{journal}");
    }

    /// Config for the old-corpus priority tests: exactly one neuron per run.
    ///
    /// The same seeded, cache-backed single-batch run the unchecked-first tests
    /// use, narrowed to one candidate so the uuid the sweep reaches first is the
    /// only one screened.
    fn old_corpus_cfg(
        creature: std::path::PathBuf,
        train: std::path::PathBuf,
        out: std::path::PathBuf,
        learnings_dir: std::path::PathBuf,
        old_corpus_first: Option<bool>,
    ) -> OckhamConfig {
        OckhamConfig {
            candidates: 1,
            old_corpus_first,
            ..unchecked_first_cfg(creature, train, out, learnings_dir, None)
        }
    }

    /// File one verdict under a corpus identity this run will never load.
    fn seed_prior_corpus(
        learnings_dir: &std::path::Path,
        uuid: &str,
        outcome: Outcome,
        unix_secs: u64,
    ) {
        let store = LearningsStore::new(learnings_dir, "an-older-corpus".into(), "GRQ-23".into());
        store
            .append(&crate::learnings::Learning {
                version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                scan_block_records: None,
                uuid: uuid.into(),
                kind: "identity".into(),
                outcome,
                unix_secs,
                host: "GRQ-23".into(),
                full_delta: None,
                group: None,
            })
            .unwrap();
    }

    /// The first **neuron** a control run — same seed, no old-corpus hint —
    /// reaches.
    ///
    /// Every visit is a candidate the shared engine builds now (#182), so a
    /// batch of one no longer walks past its edges to a neuron: the run is
    /// given batches enough to reach one, and the first neuron in visit order
    /// is the answer.
    fn control_screened(tmp: &std::path::Path, uuids: &[&str]) -> String {
        let (creature, train) = hidden_paths(tmp, uuids);
        let learnings_dir = tmp.join("learnings");
        let store = screens_store(&learnings_dir, &train);
        let cfg = OckhamConfig {
            max_experiments: Some(visit_budget(uuids.len())),
            ..old_corpus_cfg(creature, train, tmp.join("out"), learnings_dir, None)
        };
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        first_neuron_visited(&store).expect("the walk must reach a hidden neuron")
    }

    /// Batches of one enough to walk every visit of a `hidden`-neuron fixture
    /// from [`hidden_paths`]: the neuron itself and its two edges.
    fn visit_budget(hidden: usize) -> u64 {
        hidden as u64 * 3
    }

    /// The first hidden-neuron visit in the order the records were filed.
    fn first_neuron_visited(store: &LearningsStore) -> Option<String> {
        visits_in_order(store)
            .into_iter()
            .find(|v| crate::sweep::parse_synapse_key(v).is_none())
    }

    /// [`screened_this_run`] narrowed to hidden-neuron visits (#138).
    fn neurons_screened_this_run(store: &LearningsStore, after: u64) -> Vec<String> {
        screened_this_run(store, after)
            .into_iter()
            .filter(|v| crate::sweep::parse_synapse_key(v).is_none())
            .collect()
    }

    /// Every uuid this run visited, in the order the records were filed.
    fn visits_in_order(store: &LearningsStore) -> Vec<String> {
        store
            .load_screens()
            .unwrap()
            .into_iter()
            .map(|s| s.uuid)
            .collect()
    }

    /// Issue #88: a neuron an older corpus removed is still on the incumbent and
    /// unchecked here, so it is the first thing this run looks at — ahead of the
    /// neurons the seeded permutation would otherwise have reached first.
    ///
    /// Since Issue #101 the run acts on that evidence twice, so the budget is
    /// two experiments rather than one: the replay stage re-scores the old
    /// winner against the corpus in hand first, and the sweep then visits it
    /// ahead of the neurons with no history. The flat scorer rejects the replay,
    /// so that first visit is filed as a `known-failure` skip rather than a
    /// screen — this corpus has just judged the uuid, and a visit is a visit.
    /// The assertion moved from "the one uuid screened" to "the first uuid
    /// visited" for that reason, and still discriminates: without the priority
    /// the sweep would have reached `reached` first, as the sibling test shows.
    #[test]
    fn an_old_corpus_win_is_screened_before_neurons_with_no_history() {
        let uuids = ["h_a", "h_b", "h_c", "h_d"];
        let control = tempfile::tempdir().unwrap();
        let reached = control_screened(control.path(), &uuids);
        let target = uuids
            .iter()
            .find(|u| **u != reached)
            .expect("a neuron the control run did not reach");

        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &uuids);
        let learnings_dir = tmp.path().join("learnings");
        seed_prior_corpus(&learnings_dir, target, Outcome::Accepted, 10);
        let store = screens_store(&learnings_dir, &train);
        let cfg = OckhamConfig {
            max_experiments: Some(2),
            ..old_corpus_cfg(creature, train, tmp.path().join("out"), learnings_dir, None)
        };
        assert!(
            cfg.old_corpus_first_enabled(),
            "--learnings-dir turns it on"
        );
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        assert_eq!(
            visits_in_order(&store)
                .iter()
                .find(|v| crate::sweep::parse_synapse_key(v).is_none())
                .map(String::as_str),
            Some(*target),
            "the old-corpus win must be checked before neurons with no history"
        );
        // The reorder happens after `permutation_identity` is hashed, so the
        // journal must say it happened for the run to be reconstructable.
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(journal.contains(r#""old_corpus_first":1"#), "{journal}");
    }

    #[test]
    fn old_corpus_first_off_keeps_the_order_the_run_would_have_had() {
        let uuids = ["h_a", "h_b", "h_c", "h_d"];
        let control = tempfile::tempdir().unwrap();
        let reached = control_screened(control.path(), &uuids);
        let target = uuids.iter().find(|u| **u != reached).unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &uuids);
        let learnings_dir = tmp.path().join("learnings");
        seed_prior_corpus(&learnings_dir, target, Outcome::Accepted, 10);
        let store = screens_store(&learnings_dir, &train);
        let cfg = old_corpus_cfg(
            creature,
            train,
            tmp.path().join("out"),
            learnings_dir,
            Some(false),
        );
        let cfg = OckhamConfig {
            max_experiments: Some(visit_budget(uuids.len())),
            ..cfg
        };
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        assert_eq!(
            first_neuron_visited(&store).as_deref(),
            Some(reached.as_str()),
            "with the priority off the seeded permutation stands"
        );
    }

    /// The near miss this must not make: old data is a hint, so a foreign-corpus
    /// **rejection** must not suppress the candidate the way this corpus's own
    /// fresh rejection does.
    #[test]
    fn a_prior_corpus_rejection_does_not_suppress_this_run() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b"]);
        let learnings_dir = tmp.path().join("learnings");
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        for uuid in ["h_a", "h_b"] {
            seed_prior_corpus(&learnings_dir, uuid, Outcome::Rejected, now);
        }
        let store = screens_store(&learnings_dir, &train);
        let cfg = OckhamConfig {
            candidates: 2,
            ..old_corpus_cfg(creature, train, tmp.path().join("out"), learnings_dir, None)
        };
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        let records = store.load_screens().unwrap();
        assert_eq!(records.len(), 2, "{records:?}");
        assert!(
            records
                .iter()
                .all(|s| s.kind != crate::learnings::SCREEN_KIND_KNOWN_FAILURE),
            "a foreign-corpus rejection must not suppress a candidate: {records:?}"
        );
    }

    /// Config for the coverage-tail tests: a seeded cache and screening on.
    ///
    /// `screen_threshold` is high enough that the scripted scorer's candidates
    /// lose the sampled screen, which is what a real batch mostly does — and a
    /// loser is the case the tail files coverage for. The winner case has its
    /// own test.
    fn coverage_tail_cfg(
        creature: std::path::PathBuf,
        train: std::path::PathBuf,
        out: std::path::PathBuf,
        learnings_dir: std::path::PathBuf,
        candidates: usize,
        max_experiments: u64,
    ) -> OckhamConfig {
        OckhamConfig {
            creature,
            training_data: train,
            output_dir: out,
            timeout: Duration::from_secs(30),
            max_experiments: Some(max_experiments),
            seed: Some(1),
            candidates,
            screen_sample_rate: Some(0.5),
            screen_threshold: 1.0,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            ..test_defaults()
        }
    }

    /// Issue #308: a ranked single-synapse edge gains one synapse of complexity
    /// (~1e-8), far below the default `min_improvement` of 1e-6. It is screened
    /// and full-scored alone and accepted on any strictly higher full score.
    #[test]
    fn a_ranked_edge_is_accepted_on_a_gain_below_min_improvement() {
        use crate::fixtures::{creature, neuron, synapse};
        let tmp = tempfile::tempdir().unwrap();
        let incumbent = creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("TANH")),
                neuron("hidden", "h2", 0.0, Some("TANH")),
                neuron("hidden", "h3", 0.0, Some("TANH")),
                neuron("hidden", "d", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("input-0", "h2", 1.0),
                synapse("input-0", "h3", 1.0),
                synapse("h1", "d", 0.5),
                synapse("h2", "d", 0.5),
                synapse("h3", "d", 0.5),
                synapse("d", "output-0", 1.0),
            ],
        );
        let creature_path = tmp.path().join("creature.json");
        std::fs::write(
            &creature_path,
            neat_core::creature_to_json_pretty(&incumbent).unwrap(),
        )
        .unwrap();
        let train = tmp.path().join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        let cfg = OckhamConfig {
            creature: creature_path,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(40),
            seed: Some(1),
            candidates: 4,
            screen_sample_rate: Some(0.5),
            ..test_defaults()
        };
        assert_eq!(cfg.min_improvement, crate::config::DEFAULT_MIN_IMPROVEMENT);
        // Only the first full-scored entry gains, and by one synapse's worth.
        // Every unranked candidate scores flat on the sample, so the screen
        // drops it and only a ranked edge can reach the full corpus.
        let mut stem_scores = std::collections::BTreeMap::new();
        stem_scores.insert("i000".to_string(), 0.50 + 1e-8);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert!(run.accepts >= 1, "accepts {}", run.accepts);
        let best: CreatureExport = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        // The edge's source fed nothing else, so cleanup strands it with the edge.
        assert_eq!(
            best.neurons
                .iter()
                .filter(|n| n.neuron_type == "hidden")
                .count(),
            3,
            "{:?}",
            best.neurons
        );
        assert_eq!(
            best.synapses.iter().filter(|s| s.to_uuid == "d").count(),
            2,
            "a ranked edge into d was cut: {:?}",
            best.synapses
        );
    }

    /// A creature where `h1`, `h2` and `h3` feed `d` and `d` feeds the output:
    /// every edge into `d` is a ranked edge (Issue #308).
    fn ranked_fan_paths(tmp: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
        use crate::fixtures::{creature, neuron, synapse};
        let incumbent = creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("TANH")),
                neuron("hidden", "h2", 0.0, Some("TANH")),
                neuron("hidden", "h3", 0.0, Some("TANH")),
                neuron("hidden", "d", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("input-0", "h2", 1.0),
                synapse("input-0", "h3", 1.0),
                synapse("h1", "d", 0.5),
                synapse("h2", "d", 0.5),
                synapse("h3", "d", 0.5),
                synapse("d", "output-0", 1.0),
            ],
        );
        let creature_path = tmp.join("creature.json");
        std::fs::write(
            &creature_path,
            neat_core::creature_to_json_pretty(&incumbent).unwrap(),
        )
        .unwrap();
        let train = tmp.join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        (creature_path, train)
    }

    /// Issue #308, replay: a ranked edge an earlier run accepted on a one-synapse
    /// gain (`full_delta` ~1e-8, under `--min-improvement`) is replayed on its
    /// own at the strictly-higher floor. Rebuilt as an ordinary candidate it
    /// would be re-judged at the 1e-6 floor and filed as a seven-day failure.
    #[test]
    fn a_replayed_ranked_edge_is_cut_again_not_filed_as_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = ranked_fan_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        let edge = crate::sweep::synapse_key("h1", "d");
        store
            .append(&crate::learnings::Learning {
                version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                scan_block_records: None,
                uuid: edge.clone(),
                kind: "synapse".into(),
                outcome: Outcome::Accepted,
                unix_secs: 10,
                host: "t".into(),
                full_delta: Some(1e-8),
                group: None,
            })
            .unwrap();
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 4,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        assert_eq!(cfg.min_improvement, crate::config::DEFAULT_MIN_IMPROVEMENT);
        let mut stem_scores = std::collections::BTreeMap::new();
        stem_scores.insert("i000".to_string(), 0.50 + 1e-8);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();

        assert_eq!(run.accepts, 1, "the replayed edge is cut again");
        assert_eq!(run.stop_reason, "replay-accepts");
        let best: CreatureExport = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            best.synapses.iter().filter(|s| s.to_uuid == "d").count(),
            2,
            "the ranked edge into d is gone: {:?}",
            best.synapses
        );
        assert!(
            store
                .load()
                .unwrap()
                .iter()
                .all(|l| l.outcome != Outcome::Rejected),
            "an accept below --min-improvement must not be filed as a failure"
        );
    }

    /// Issue #308, replay: two ranked edges that each gained 1e-8 are never swept
    /// into one combined plan, and never share a cohort — the cohort's one
    /// loser would be filed `Rejected` with a delta under the floor and so
    /// suppressed for seven days. Each replays alone; the edge not chosen this
    /// pass keeps its `Accepted` record and stays replayable.
    #[test]
    fn replayed_ranked_edges_are_scored_alone_not_in_a_combined_plan() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = ranked_fan_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        for (i, from) in ["h1", "h2"].into_iter().enumerate() {
            store
                .append(&crate::learnings::Learning {
                    version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: crate::sweep::synapse_key(from, "d"),
                    kind: "synapse".into(),
                    outcome: Outcome::Accepted,
                    unix_secs: 10 + i as u64,
                    host: "t".into(),
                    full_delta: Some(1e-8),
                    group: None,
                })
                .unwrap();
        }
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 4,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        // Every cohort's first individual gains 1e-8: with two ranked edges in
        // one cohort the second would be filed `Rejected` at that delta.
        let mut stem_scores = std::collections::BTreeMap::new();
        stem_scores.insert("i000".to_string(), 0.50 + 1e-8);
        stem_scores.insert("i001".to_string(), 0.50 + 1e-8);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(
            journal.contains(r#""individuals":1,"bundles":0"#),
            "one ranked edge per cohort, no combined plan: {journal}"
        );
        assert!(
            !journal.contains(r#""individuals":2"#),
            "two ranked edges shared a cohort: {journal}"
        );
        assert_eq!(run.accepts, 1, "the replayed edge is cut");
        let known = store.load().unwrap();
        assert!(
            known.iter().all(|l| l.outcome != Outcome::Rejected),
            "an edge that lost no cohort is not filed as a failure: {known:?}"
        );
        // The newest record replays first; the other is still a confirmed win.
        let best: CreatureExport = serde_json::from_str(
            &std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap(),
        )
        .unwrap();
        let left: Vec<String> = crate::learnings::ranked_confirmed(&known, &best, 1e-6)
            .into_iter()
            .map(|c| c.uuid)
            .collect();
        assert_eq!(
            left,
            vec![crate::sweep::synapse_key("h1", "d")],
            "the unchosen edge remains replayable"
        );
    }

    /// Issue #308, coverage tail: the tail files screen records and full-scores
    /// nothing, so it screens a ranked edge like any other visit rather than at
    /// the ranked threshold. On this creature every hidden-to-output edge ranks
    /// and the tail still advances coverage over all of them, as before.
    #[test]
    fn the_coverage_tail_screens_ranked_edges_like_any_other_visit() {
        let tmp = tempfile::tempdir().unwrap();
        let uuids = ["h_a", "h_b", "h_c", "h_d", "h_e"];
        let creature = tmp.path().join("creature.json");
        // Weight 1.0 into the output: these edges rank.
        let c = hidden_creature_weighted(&uuids, "IDENTITY", 1.0);
        std::fs::write(&creature, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let train = tmp.path().join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_verdicts(&store, &[("h_a", Outcome::Accepted, None, 10)]);
        let cfg = coverage_tail_cfg(creature, train, tmp.path().join("out"), learnings_dir, 2, 4);
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();

        assert_eq!(run.stop_reason, "replay-accepts");
        let mut screened = screened_this_run(&store, 10);
        screened.dedup();
        assert_eq!(
            screened.len(),
            6,
            "the tail files a record for every visit it reaches: {screened:?}"
        );
        assert!(
            screened
                .iter()
                .any(|v| v.ends_with("output-0") && crate::sweep::parse_synapse_key(v).is_some()),
            "an edge into the output is among the tail's visits: {screened:?}"
        );
    }

    /// Issue #91: an accept ended the run the moment it landed, so every run
    /// that replayed a known win screened nothing — nine consecutive
    /// GRQ-sampler check-ins reported `progress: 0 newly screened this run`
    /// while the razor kept cutting.
    #[test]
    fn a_replay_accept_still_spends_the_rest_of_the_budget_on_coverage() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d", "h_e"]);
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_verdicts(&store, &[("h_a", Outcome::Accepted, None, 10)]);
        let mut cfg =
            coverage_tail_cfg(creature, train, tmp.path().join("out"), learnings_dir, 2, 4);
        // Issue #316: neurons and unranked edges now share one explore-key
        // stream, and at seed 1 the tail's six visits are all edges; seed 2
        // reaches both kinds, which is what this test is about.
        cfg.seed = Some(2);
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();

        assert_eq!(run.accepts, 1);
        assert_eq!(
            run.stop_reason, "replay-accepts",
            "the accept still names why the search ended"
        );
        // Deduplicated: a tail that runs out of unchecked visits restarts the
        // sweep and re-screens the stalest, exactly as #77 intends. Neurons and
        // edges alike, since the tail walks the whole pool (#138).
        let mut screened = screened_this_run(&store, 10);
        screened.dedup();
        assert_eq!(
            screened.len(),
            6,
            "the accept ends the search, not the run's coverage duty: {screened:?}"
        );
        assert!(
            !screened.iter().any(|v| v == "h_a"),
            "h_a was cut, so it is no longer a visit: {screened:?}"
        );
        assert_eq!(
            screened
                .iter()
                .filter(|v| crate::sweep::parse_synapse_key(v).is_none())
                .collect::<Vec<_>>(),
            // Issue #316: the tail's batches alternate the strategy and age
            // streams over one explore-key order of both kinds, at seed 2.
            vec!["h_b", "h_e"],
            "the tail advances neuron coverage too: {screened:?}"
        );
        assert_eq!(run.newly_screened, 6);
        let best = std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap();
        assert!(
            // 4 hidden neurons, the 9 ordered synapse pairs left after the cut
            // and the one bare deletion the bypass edge is eligible for are one
            // visit population since Issue #137 and #309.
            best.contains("sweep 6/14"),
            "the check-in tag must report the coverage the run finished on, not the \
             coverage at the cut: {best}"
        );
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(
            journal.contains(r#""newly_screened":6"#),
            "the stop record carries the coverage the run advanced: {journal}"
        );
        assert!(
            journal.contains(r#""record":"coverageTail""#) && journal.contains(r#""ended":"#),
            "the tail's own end is journalled, not folded into the accept's stop reason: \
             {journal}"
        );
    }

    /// A creature whose one hidden neuron fans in from `inputs` inputs.
    ///
    /// Cutting the neuron rewires every input straight to the output, so the
    /// accept both **changes the denominator** and mints visit keys the fleet
    /// has never screened — the topology rebuild Issue #171 has to stay
    /// consistent across. The razor refuses an input-sourced edge, so those new
    /// visits are reached, blocked and counted as checked after the cut.
    fn fan_in_paths(
        tmp: &std::path::Path,
        inputs: usize,
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        use crate::fixtures::{neuron, synapse};
        let mut synapses: Vec<neat_core::SynapseExport> = (0..inputs)
            // Inside the band that already lost (Issue #308): none of these is a
            // ranked edge, which would be a batch of its own.
            .map(|i| {
                synapse(
                    &format!("input-{i}"),
                    "h_a",
                    crate::ordering::RANKED_EDGE_LOST_BAND.0,
                )
            })
            .collect();
        synapses.push(synapse("h_a", "output-0", 1.0));
        let c = crate::fixtures::creature(
            inputs,
            1,
            vec![
                neuron("hidden", "h_a", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            synapses,
        );
        let creature = tmp.join("creature.json");
        std::fs::write(&creature, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let train = tmp.join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[
                (vec![1.0f32; inputs], vec![1.0f32]),
                (vec![2.0f32; inputs], vec![2.0f32]),
            ],
        )
        .unwrap();
        (creature, train)
    }

    /// `(checked, checkable, percent)` from the `sweep X/Y (Z% …)` clause of
    /// the check-in subject held in `best.json`'s `ockham` tag.
    fn subject_sweep(best: &str) -> (usize, usize, String) {
        let value: serde_json::Value = serde_json::from_str(best).unwrap();
        let subject = value["tags"]
            .as_array()
            .expect("creature tags")
            .iter()
            .find(|t| t["name"] == "ockham")
            .and_then(|t| t["value"].as_str())
            .expect("ockham tag")
            .to_string();
        let clause = subject
            .split_once("sweep ")
            .unwrap_or_else(|| panic!("no sweep clause in the subject: {subject}"))
            .1;
        let (figures, rest) = clause.split_once(" (").expect("sweep figures");
        let (checked, checkable) = figures.split_once('/').expect("checked/checkable");
        let percent = rest.split_once('%').expect("percentage").0;
        (
            checked.trim().parse().expect("checked"),
            checkable.trim().parse().expect("checkable"),
            percent.to_string(),
        )
    }

    /// The same three figures from the `sweep:` line of `coverage.txt`.
    fn description_sweep(text: &str) -> (usize, usize, String) {
        let line = text
            .lines()
            .find(|l| l.starts_with("sweep:"))
            .unwrap_or_else(|| panic!("no sweep line in the description: {text}"));
        let fields: Vec<&str> = line.split_whitespace().collect();
        let percent = fields
            .iter()
            .find(|f| f.starts_with('('))
            .expect("percentage")
            .trim_start_matches('(')
            .trim_end_matches('%');
        (
            fields[1].parse().expect("checked"),
            fields[3].parse().expect("checkable"),
            percent.to_string(),
        )
    }

    /// Issue #171: one snapshot behind the subject and the description alike.
    ///
    /// The check-in tag was stamped at the accept and re-stamped only when a
    /// **coverage tail** ran, so a search accept — which rebuilds the sweep and
    /// keeps screening — left the subject reporting the coverage at the cut
    /// while `coverage.txt`, written when the run ended, reported everything
    /// screened after it. That is the GRQ-sampler commit reporting
    /// `sweep 10338/55649 (18.6%)` in its subject and `13481/55649 (24.2%)` in
    /// its body.
    #[test]
    fn a_search_accept_reports_one_snapshot_in_the_subject_and_the_description() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = fan_in_paths(tmp.path(), 6);
        let learnings_dir = tmp.path().join("learnings");
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(2),
            seed: Some(1),
            candidates: 8,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert!(run.accepts >= 1, "the run must publish an accept to stamp");

        let best = std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap();
        let text =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert_eq!(
            subject_sweep(&best),
            description_sweep(&text),
            "the subject and the description must render one snapshot\nbest: {best}\n\
             coverage.txt: {text}"
        );
        // The cut rewired the fan-in's input edges onto the output, so the
        // accept both shrank the denominator and minted visit keys nothing had
        // screened. The published figures are the ones measured after that
        // rebuild — and the experiment cap stops the run while the creature
        // still carries visits, so they are a real snapshot rather than the
        // empty creature an unbounded scripted winner grinds down to (#182).
        // The snapshot's ten visits are five edges plus a bare deletion for
        // each: every input's only outgoing edge is eligible (#309), and seven
        // of the ten had been screened when the experiment cap stopped the run.
        assert_eq!(
            description_sweep(&text),
            (7, 10, "70.0".to_string()),
            "the figures are the final snapshot's, not the accept's: {text}"
        );
        assert!(
            text.contains("snapshot:  final · creature "),
            "the description names the snapshot every figure came from: {text}"
        );
        let json =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_JSON_FILE))
                .unwrap();
        let report: crate::coverage::CoverageReport = serde_json::from_str(&json).unwrap();
        let (checked, checkable, percent) = description_sweep(&text);
        assert_eq!(
            (report.coverage.checked, report.coverage.checkable),
            (checked, checkable)
        );
        assert_eq!(format!("{:.1}", report.coverage.percent()), percent);
        assert_eq!(
            report.snapshot.as_ref().map(|s| s.stage),
            Some(crate::coverage::SnapshotStage::Final),
            "the JSON names the same snapshot the text does: {json}"
        );
    }

    /// The replay/rebase path publishes the same one snapshot (Issue #171).
    ///
    /// A replayed win opens a coverage tail, and the tail keeps screening after
    /// `best.json` was published — the case #91 first re-stamped for. The
    /// subject and the description must still agree figure for figure.
    #[test]
    fn a_replay_accept_reports_one_snapshot_in_the_subject_and_the_description() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d", "h_e"]);
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_verdicts(&store, &[("h_a", Outcome::Accepted, None, 10)]);
        let cfg = coverage_tail_cfg(creature, train, tmp.path().join("out"), learnings_dir, 2, 4);
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert_eq!(run.stop_reason, "replay-accepts");

        let best = std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap();
        let text =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert_eq!(
            subject_sweep(&best),
            description_sweep(&text),
            "the tail screened after the accept published, so both surfaces must \
             report what it finished on\nbest: {best}\ncoverage.txt: {text}"
        );
    }

    /// The tail honours unchecked-first selection (#38): it screens the neuron
    /// the fleet has never checked before recycling a stale one.
    #[test]
    fn the_coverage_tail_screens_the_unchecked_neuron_first() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d", "h_e"]);
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_verdicts(&store, &[("h_a", Outcome::Accepted, None, 10)]);
        seed_screens(&store, &[("h_c", 10), ("h_d", 20), ("h_e", 30)]);
        // The edge half of the pool is already checked. Cutting h_a adds one
        // never-screened bypass edge, `input-0 → output-0`, and its bare deletion
        // (Issue #309), so block A holds h_b and those two edge visits, in
        // explore-key order (Issue #316); a three-visit batch reaches all of
        // them and no stale neuron.
        seed_synapse_screens(&store, &["h_a", "h_b", "h_c", "h_d", "h_e"], 10);
        let cfg = coverage_tail_cfg(creature, train, tmp.path().join("out"), learnings_dir, 3, 2);
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();

        assert_eq!(run.stop_reason, "replay-accepts");
        assert_eq!(
            neurons_screened_this_run(&store, 30),
            vec!["h_b"],
            "h_b is the only never-screened neuron left, so it goes first: {:?}",
            screened_this_run(&store, 30)
        );
    }

    /// An accept that leaves nothing unchecked stops exactly as it always did.
    #[test]
    fn an_accept_that_leaves_no_hidden_neurons_stops_at_once() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_verdicts(
            &store,
            &[
                ("h_a", Outcome::Accepted, None, 10),
                ("h_b", Outcome::Accepted, None, 20),
            ],
        );
        let cfg = coverage_tail_cfg(creature, train, tmp.path().join("out"), learnings_dir, 2, 8);
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert_eq!(run.stop_reason, "replay-accepts");
        // Both hidden neurons were cut. The collapse rewired `input-0` straight
        // to the output, and that one edge is the only visit left: the tail
        // screens it — a candidate the shared engine builds now (#182) — and
        // then has nothing else, so it recycles that same visit until the
        // experiment budget ends (#77). Deduplicated, because what this test
        // pins is *which* visits were left, not how often #77 recycled them.
        let mut screened = screened_this_run(&store, 20);
        screened.dedup();
        assert_eq!(
            screened,
            vec![crate::sweep::synapse_key("input-0", "output-0")],
            "no neuron is left to screen"
        );
    }

    /// A sampled winner the tail finds is a lead nothing in this run will
    /// score, so filing it as checked would bury it behind every unchecked
    /// neuron on the next run's sweep (Issue #91). It stays unchecked.
    #[test]
    fn the_coverage_tail_leaves_its_sampled_winners_unchecked() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c"]);
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_verdicts(&store, &[("h_a", Outcome::Accepted, None, 10)]);
        // Threshold 0: every scripted candidate beats the sampled incumbent,
        // so the tail's whole batch is winners.
        let cfg = OckhamConfig {
            screen_threshold: 0.0,
            ..coverage_tail_cfg(creature, train, tmp.path().join("out"), learnings_dir, 2, 3)
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();

        assert_eq!(run.stop_reason, "replay-accepts");
        // Every record the tail filed is a **blocked** visit — an edge whose
        // source is not a listed neuron (#138), which is coverage the run
        // genuinely made. Not one sampled winner is among them.
        let filed: Vec<crate::learnings::Screened> = store
            .load_screens()
            .unwrap()
            .into_iter()
            .filter(|s| s.unix_secs > 10)
            .collect();
        assert!(
            filed
                .iter()
                .all(|s| s.kind == crate::learnings::SCREEN_KIND_SKIPPED),
            "a winner nothing will score must not be filed as checked: {filed:?}"
        );
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(
            journal.contains(r#""record":"coverageTail""#),
            "the tail still journals what it did: {journal}"
        );
    }

    /// Replaces `the_last_allowed_search_accept_still_screens_for_coverage`
    /// (Issue #96): with the accept cap gone a search accept opens no tail —
    /// it restarts the sweep and the run keeps searching and screening on the
    /// budget it has left.
    #[test]
    fn a_search_accept_keeps_searching_instead_of_opening_a_tail() {
        let tmp = tempfile::tempdir().unwrap();
        // `TANH` relays, and enough of them: every accept must remove one
        // neuron, never every relay at once, for the creature to outlast the
        // six-experiment budget this test spends.
        let (creature, train) = hidden_paths_with(
            tmp.path(),
            &["h_a", "h_b", "h_c", "h_d", "h_e", "h_f", "h_g", "h_h"],
            "TANH",
        );
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        // Threshold 0 so the first batch's candidates clear the screen, reach
        // full scoring and accept — the search accept this test is about.
        let cfg = OckhamConfig {
            screen_threshold: 0.0,
            ..coverage_tail_cfg(creature, train, tmp.path().join("out"), learnings_dir, 1, 6)
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();

        assert!(
            run.accepts > 1,
            "the search runs on past its first accept: {run:?}"
        );
        assert_eq!(
            run.stop_reason, "max-experiments",
            "no accept stops it: the search runs on until nothing is left to \
             cut, or the budget ends — and with every edge cuttable through \
             the shared engine (#182) this creature outlasts the budget: {run:?}"
        );
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(
            !journal.contains(r#""record":"coverageTail""#),
            "a search accept opens no tail — the search itself screens on: {journal}"
        );
        assert!(
            !screened_this_run(&store, 0).is_empty(),
            "the run still advances coverage while it searches"
        );
    }

    /// The tail is refused when there is no sampled screen to check candidates
    /// with. The "no screen store" half of this test went with the accept cap
    /// (Issue #96): it drove the refusal through a *search* accept, and a
    /// search accept no longer opens a tail. The store guard itself stands —
    /// `known` grows in-run even without a store — it is simply no longer
    /// reachable from the run loop in a test.
    #[test]
    fn no_tail_without_a_sampled_screen() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c"]);
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_verdicts(&store, &[("h_a", Outcome::Accepted, None, 10)]);
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(4),
            seed: Some(1),
            candidates: 1,
            screen_sample_rate: None,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert_eq!(run.stop_reason, "replay-accepts");
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(
            !journal.contains(r#""record":"coverageTail""#),
            "with no sampled screen there is nothing to screen with: {journal}"
        );
    }

    #[test]
    fn unchecked_first_off_ignores_coverage_but_keeps_bounded_exploration() {
        let tmp = tempfile::tempdir().unwrap();
        let uuids = ["h_a", "h_b", "h_c", "h_d"];
        let (creature, train) = hidden_paths(tmp.path(), &uuids);
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_screens(&store, &[("h_a", 10), ("h_b", 20)]);

        let cfg = unchecked_first_cfg(
            creature,
            train.clone(),
            tmp.path().join("out"),
            learnings_dir,
            Some(false),
        );
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        // The seeded walk, edges included (#138), with the bounded exploration
        // slots of Issue #316 and no coverage partition: with the flag off the
        // two seeded screens above are not block B, so they get no deferral.
        // The cache's lifetime times still order the age slots.
        let mut seeded = Sweep::with_ordering(
            &hidden_creature(&uuids),
            &ActivationStats::empty(),
            1,
            crate::ordering::OrderingConfig::default(),
        );
        seeded.prefer_exploration(&HashMap::from([
            ("h_a".to_string(), 10),
            ("h_b".to_string(), 20),
        ]));
        let walked = seeded.order;
        let screened = screened_this_run(&store, 20);
        let mut expected: Vec<String> = walked[..screened.len()].to_vec();
        expected.sort();
        assert_eq!(
            screened, expected,
            "with the flag off the walk is the seeded permutation plus the exploration slots"
        );
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(journal.contains(r#""unchecked_first":false"#), "{journal}");
    }

    #[test]
    fn the_run_journals_coverage_over_the_final_incumbent() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let learnings_dir = tmp.path().join("learnings");
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 2,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_eq!(run.accepts, 0, "a flat scorer must not accept anything");

        let journal_path = cfg.output_dir.join("experiments.jsonl");
        let report = crate::report::summarise(&[&journal_path]).unwrap();
        assert_eq!(report.hidden, Some(4));
        assert_eq!(
            report.checked,
            Some(2),
            "one batch of two candidates, and no visit walked past: every edge the
             batch offered is a candidate the shared engine builds (#182)"
        );
        assert_eq!(report.synapses, Some(8), "the edge half of the population");
        assert_eq!(report.synapses_checked, Some(1));
        assert_eq!(
            report.checkable,
            Some(12),
            "hidden neurons plus synapse visits (#137)"
        );
        assert_eq!(report.coverage_percent, Some(2.0f64 / 12.0 * 100.0));
    }

    /// A **repacked** corpus: the same records written to a fresh directory,
    /// so the authoritative content — and therefore the identity — is identical.
    fn repacked_corpus(tmp: &std::path::Path) -> std::path::PathBuf {
        let train = tmp.join("train-repacked");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        train
    }

    /// An **extended** corpus: the fixture's records plus a third, which is what
    /// the fleet actually does to the training data every few days.
    fn extended_corpus(tmp: &std::path::Path) -> std::path::PathBuf {
        let train = tmp.join("train-extended");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[
                (vec![1.0f32], vec![1.0f32]),
                (vec![2.0], vec![2.0]),
                (vec![3.0], vec![3.0]),
            ],
        )
        .unwrap();
        train
    }

    /// Screen records in the store grouped by the corpus epoch they name.
    fn screens_by_epoch(
        learnings_dir: &std::path::Path,
    ) -> std::collections::HashMap<String, Vec<String>> {
        let any = LearningsStore::new(learnings_dir, "any".into(), "t".into());
        let mut out: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();
        for s in any.load_screens().unwrap() {
            out.entry(s.corpus_identity.clone().unwrap_or_else(|| "none".into()))
                .or_default()
                .push(s.uuid);
        }
        for uuids in out.values_mut() {
            uuids.sort();
        }
        out
    }

    /// Issue #76, kept as the case it was really about: GRQ regenerating the
    /// corpus must not cost the fleet its coverage. Rewritten for #100 — what
    /// makes it the *same* corpus is identical authoritative content, which
    /// hashes to the same identity, so the second run stays in the same epoch
    /// and its coverage is cumulative.
    #[test]
    fn a_repacked_corpus_with_identical_content_keeps_its_coverage() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let learnings_dir = tmp.path().join("learnings");

        let first = coverage_files_cfg(
            creature.clone(),
            train.clone(),
            tmp.path().join("out-1"),
            Some(learnings_dir.clone()),
        );
        establish_run(&first, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_eq!(
            coverage_json(&first.output_dir).checked,
            2,
            "one batch of two candidates, and no visit walked past: every edge the
             batch offered is a candidate the shared engine builds (#182)"
        );

        let repacked = repacked_corpus(tmp.path());
        assert_eq!(
            corpus_identity(&repacked),
            corpus_identity(&train),
            "identical content must be identified as the same corpus"
        );
        let second = coverage_files_cfg(
            creature,
            repacked,
            tmp.path().join("out-2"),
            Some(learnings_dir),
        );
        establish_run(&second, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_eq!(
            coverage_json(&second.output_dir).checked,
            4,
            "a repack is the same epoch: both batches must be counted"
        );
    }

    /// Issue #100: extending the training corpus starts a fresh screening
    /// epoch. Coverage reports from zero, every hidden neuron — the two the
    /// previous epoch checked included — is eligible to be visited again, and
    /// the previous epoch's records are still in the store, still named.
    #[test]
    fn an_extended_corpus_starts_a_new_epoch_and_keeps_the_old_records() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let learnings_dir = tmp.path().join("learnings");

        let first = coverage_files_cfg(
            creature.clone(),
            train.clone(),
            tmp.path().join("out-1"),
            Some(learnings_dir.clone()),
        );
        establish_run(&first, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        let first_cov = coverage_json(&first.output_dir);
        assert_eq!(
            first_cov.checked, 2,
            "one batch of two candidates, and no visit walked past: every edge the
             batch offered is a candidate the shared engine builds (#182)"
        );

        let extended = extended_corpus(tmp.path());
        assert_ne!(
            corpus_identity(&extended),
            corpus_identity(&train),
            "an extended corpus is a different corpus"
        );
        let second = coverage_files_cfg(
            creature,
            extended.clone(),
            tmp.path().join("out-2"),
            Some(learnings_dir.clone()),
        );
        let second_run = establish_run(&second, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        let second_cov = coverage_json(&second.output_dir);
        assert_eq!(
            second_cov.checked, 2,
            "the new epoch counts its own batch alone, not the old corpus's"
        );
        assert_eq!(
            second_cov.checkable, 12,
            "every hidden neuron and every synapse visit is checkable (#137)"
        );
        assert_eq!(
            second_run.newly_screened, 2,
            "a visit checked under the old corpus is new coverage under the new one"
        );

        let epochs = screens_by_epoch(&learnings_dir);
        assert_eq!(epochs.len(), 2, "{epochs:?}");
        let old = &epochs[&corpus_identity(&train)];
        let new = &epochs[&corpus_identity(&extended)];
        assert_eq!(old.len(), 2, "the previous epoch's records are still there");
        // Issue #316: the new epoch walks the same explicit-seed order, so its
        // first (strategy-stream) visit is one the old epoch checked, which
        // shows old-epoch records do not suppress it; the second slot now goes
        // to the age stream, so it is a visit the old epoch never reached.
        // Before, both visits were exactly the old pair.
        assert_eq!(new.len(), 2, "{epochs:?}");
        assert!(
            old.iter().any(|v| new.contains(v)),
            "a visit the old epoch checked is eligible again: {epochs:?}"
        );
        assert!(
            new.iter().any(|v| !old.contains(v)),
            "the age stream reaches a visit the old epoch never checked: {epochs:?}"
        );

        // The artefact names the epoch its figures belong to, so `100%` can be
        // read as "100% of this corpus".
        let json =
            std::fs::read_to_string(second.output_dir.join(crate::coverage::COVERAGE_JSON_FILE))
                .unwrap();
        let report: crate::coverage::CoverageReport = serde_json::from_str(&json).unwrap();
        assert_eq!(
            report.corpus_identity.as_deref(),
            Some(corpus_identity(&extended).as_str())
        );
    }

    /// Issue #102 end to end: a sweep that finished one epoch, then a corpus
    /// change, must publish fresh partial coverage — never a carried-forward
    /// `100%` — while the previous epoch's work stays visible as history.
    #[test]
    fn a_finished_sweep_then_a_corpus_change_publishes_fresh_epoch_coverage() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let learnings_dir = tmp.path().join("learnings");

        // Two batches of two candidates: the whole creature, one epoch.
        let first = OckhamConfig {
            max_experiments: Some(2),
            ..coverage_files_cfg(
                creature.clone(),
                train.clone(),
                tmp.path().join("out-1"),
                Some(learnings_dir.clone()),
            )
        };
        // The epoch must be **complete before this run starts**, and two batches
        // of two cannot reach twelve visits — so the edge half of the
        // population is filed here as the fleet host that reached them would
        // file it (#136). A complete epoch is what this test is about, and
        // since #137 that means every visit, neurons and edges alike.
        file_blocked_synapse_screens(&learnings_dir, &train, &["h_a", "h_b", "h_c", "h_d"]);
        establish_run(&first, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        let complete =
            std::fs::read_to_string(first.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert!(
            complete.contains("sweep:     12 of 12 visits (100.0% of epoch)"),
            "{complete}"
        );
        assert!(
            complete.contains("synapses:  8 of 8 edge visits checked this epoch"),
            "{complete}"
        );
        assert!(
            complete.contains("unchecked: 0 remaining — sweep complete for this epoch"),
            "{complete}"
        );
        // Issue #317: nothing was checked before this run, so each of its four
        // neuron attempts is first-ever. The run reached no synapse, so there
        // is no revisit to count.
        assert!(
            complete.contains(
                "origin:    first-ever 4 · prior-epoch revisits 0 · current-epoch revisits 0"
            ),
            "{complete}"
        );

        let extended = extended_corpus(tmp.path());
        let second = coverage_files_cfg(
            creature,
            extended.clone(),
            tmp.path().join("out-2"),
            Some(learnings_dir),
        );
        establish_run(&second, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        let fresh =
            std::fs::read_to_string(second.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert!(
            fresh.contains("sweep:     2 of 12 visits (16.7% of epoch)"),
            "the new epoch reports its own coverage: {fresh}"
        );
        assert!(
            !fresh.contains("(100.0% of epoch)") && !fresh.contains("sweep complete"),
            "a corpus change cannot leave a misleading 100%: {fresh}"
        );
        assert!(
            fresh.contains(&format!(
                "epoch:     corpus {}",
                crate::coverage::short_epoch(&corpus_identity(&extended))
            )),
            "{fresh}"
        );
        assert!(
            fresh.contains("history:   12 of 12 ever checked across 2 corpus epochs"),
            "the previous epoch's work stays available, beside the percentage \
             rather than inside it: {fresh}"
        );
        // Issue #317: every visit has been checked in some epoch, and the
        // staleness figures place each by the last epoch it was checked in.
        // The first epoch's synapse records carry unix_secs 1, so it precedes
        // this one whatever the clock says. The two visits re-checked in this
        // epoch are current; the other ten were last checked one epoch ago.
        assert!(
            fresh.contains(
                "lifetime:  100.0% ever checked (all epochs, not a current-corpus score) · neurons 4 of 4 · edge visits 8 of 8"
            ),
            "{fresh}"
        );
        assert!(
            fresh.contains("never:     0 never checked · neurons 0 · edge visits 0"),
            "{fresh}"
        );
        assert!(
            fresh.contains(
                "staleness: epochs since last visit · 0: 2 · 1: 10 · 2-4: 0 · 5+: 0 · unknown: 0 · oldest 1"
            ),
            "{fresh}"
        );
        assert!(
            fresh.contains("ordering:  random · seed 1 · unchecked-first on"),
            "{fresh}"
        );

        let report = coverage_report_json(&second.output_dir);
        assert_eq!(report.coverage.percent(), 2.0f64 / 12.0 * 100.0);
        assert_eq!(
            report.history.expect("cumulative figures").checked_ever,
            12,
            "history is cumulative across epochs, synapse visits included (#137)"
        );
        assert_eq!(
            report.lifetime,
            Some(crate::lifetime::Lifetime::Available(
                crate::lifetime::LifetimeCoverage {
                    population: 12,
                    checked_ever: 12,
                    neurons: 4,
                    neurons_checked_ever: 4,
                    synapses: 8,
                    synapses_checked_ever: 8,
                    never_checked: 0,
                    neurons_never_checked: 0,
                    synapses_never_checked: 0,
                    staleness: crate::lifetime::Staleness {
                        epochs_known: 2,
                        current_epoch: 2,
                        one_epoch: 10,
                        two_to_four_epochs: 0,
                        five_plus_epochs: 0,
                        unknown: 0,
                        oldest_epochs: Some(1),
                    },
                }
            )),
            "lifetime coverage reads the same store the text above was rendered from"
        );
        assert_eq!(
            report.ordering,
            Some(crate::coverage::OrderingReport {
                strategy: "random".into(),
                seed: 1,
                unchecked_first: true,
            })
        );
        // Issue #317: every key was checked in the previous epoch, so nothing
        // is first-ever and the two keys reached are prior-epoch revisits on
        // their first attempt. The run reached each once, so none is a
        // current-epoch revisit. The store was read before this run's records
        // were merged in, so the origins describe the store as the run opened.
        assert!(
            fresh.contains(
                "origin:    first-ever 0 · prior-epoch revisits 2 · current-epoch revisits 0"
            ),
            "{fresh}"
        );
        assert_eq!(
            report.passes.expect("passes is present").origins,
            Some(crate::lifetime::VisitOrigins {
                first_ever: crate::coverage::VisitCounts {
                    total: 0,
                    neurons: 0,
                    synapses: 0,
                },
                // Issue #316: which two visits the first batch reaches moved
                // with the alternating streams (it was one neuron and one
                // edge); the total of two prior-epoch revisits is unchanged.
                prior_epoch_revisits: crate::coverage::VisitCounts {
                    total: 2,
                    neurons: 0,
                    synapses: 2,
                },
                current_epoch_revisits: crate::coverage::VisitCounts {
                    total: 0,
                    neurons: 0,
                    synapses: 0,
                },
            }),
            "the origins are classified against the store as the run opened"
        );
    }

    /// Issue #317: a legacy screen directory that cannot be read is skipped
    /// without failing the run, so its records are missing from the history.
    /// The run carries on and prunes, but never claims what only the whole
    /// history could establish: no never-checked or staleness figures, and no
    /// visit origins, where a key with no record might simply have its record
    /// in the directory that was skipped.
    #[test]
    fn a_corrupt_legacy_screen_directory_withholds_lifetime_claims_and_origins() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b"]);
        let learnings_dir = tmp.path().join("learnings");
        let legacy = learnings_dir.join("screens-corrupt-corpus");
        std::fs::create_dir_all(&legacy).unwrap();
        std::fs::write(legacy.join("GRQ-23.jsonl"), "{not json\n").unwrap();

        let cfg = OckhamConfig {
            max_experiments: Some(2),
            ..coverage_files_cfg(
                creature,
                train,
                tmp.path().join("out"),
                Some(learnings_dir.clone()),
            )
        };
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50))
            .expect("an unreadable legacy directory must not stop the run");

        let text =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert!(
            text.contains(
                "lifetime:  unavailable (screen history incomplete: unreadable legacy screen \
                 records skipped: screens-corrupt-corpus) — lifetime coverage, staleness and \
                 visit origins unknown"
            ),
            "{text}"
        );
        for withheld in ["origin:", "never:", "staleness:"] {
            assert!(
                !text.contains(withheld),
                "{withheld} must be omitted:\n{text}"
            );
        }
        assert!(
            !text.contains("progress:  0 newly checked"),
            "the current-epoch sweep carries on: {text}"
        );

        let report = coverage_report_json(&cfg.output_dir);
        assert!(
            matches!(
                report.lifetime,
                Some(crate::lifetime::Lifetime::Unavailable { .. })
            ),
            "{:?}",
            report.lifetime
        );
        assert_eq!(report.passes.expect("passes is present").origins, None);
        assert!(report.newly_screened > 0, "{report:?}");
        assert!(
            screens_by_epoch(&learnings_dir)
                .values()
                .any(|uuids| !uuids.is_empty()),
            "this run's own records are still filed"
        );
    }

    /// The neurons a previous epoch could propose nothing for — `blocked`, and
    /// a standing full-corpus failure — are unchecked again under a new corpus,
    /// so a new epoch never opens already claiming coverage it has not measured.
    #[test]
    fn a_blocked_or_failed_neuron_is_eligible_again_in_the_new_epoch() {
        let tmp = tempfile::tempdir().unwrap();
        let (_, train) = hidden_paths(tmp.path(), &["h_a", "h_b"]);
        let learnings_dir = tmp.path().join("learnings");
        let old = screens_store(&learnings_dir, &train);
        for (uuid, kind) in [
            ("h_a", crate::learnings::SCREEN_KIND_SKIPPED),
            ("h_b", crate::learnings::SCREEN_KIND_KNOWN_FAILURE),
        ] {
            old.append_screen(&Screened {
                blocked_reason: Default::default(),
                version: crate::learnings::SCREENS_VISIT_FORMAT_VERSION,
                scan_block_records: None,
                uuid: uuid.into(),
                kind: kind.into(),
                outcome: ScreenOutcomeKind::Loser,
                unix_secs: 10,
                host: "t".into(),
                corpus_identity: Some(old.corpus_identity().to_string()),
            })
            .unwrap();
        }
        let creature = hidden_creature(&["h_a", "h_b"]);
        let history = old.load_screens().unwrap();
        let before = crate::coverage::coverage(&creature, &HashSet::new(), &history, 0);
        assert_eq!(before.checked, 2, "both were visited under the old corpus");
        assert_eq!(before.blocked, 1);

        let extended = extended_corpus(tmp.path());
        let new = screens_store(&learnings_dir, &extended);
        let epoch = crate::learnings::current_epoch_screens(
            new.load_screens().unwrap(),
            new.corpus_identity(),
        );
        let after = crate::coverage::coverage(&creature, &HashSet::new(), &epoch, 0);
        assert_eq!(after.checked, 0, "neither is checked under the new corpus");
        assert_eq!(after.blocked, 0);
        assert_eq!(
            after.unchecked(),
            after.checkable,
            "both are eligible to be visited again — and so is every synapse visit"
        );
        assert_eq!(
            new.load_screens().unwrap().len(),
            2,
            "and both records are still readable"
        );
    }

    fn corpus_identity(train: &std::path::Path) -> String {
        crate::corpus::corpus_info(train, &TrainingDataConfig::new(1, 1))
            .unwrap()
            .identity
    }

    /// Ordered synapse pairs on a written `best.json` — the edge half of the
    /// coverage denominator since Issue #137.
    fn synapse_pairs(best: &std::path::Path) -> usize {
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(best).unwrap()).unwrap();
        v["synapses"]
            .as_array()
            .expect("synapses")
            .iter()
            .map(|s| {
                // Named keys, so a rename fails the test loudly rather than
                // collapsing every edge onto one empty pair.
                (
                    s["fromUUID"].as_str().expect("fromUUID").to_string(),
                    s["toUUID"].as_str().expect("toUUID").to_string(),
                )
            })
            .collect::<HashSet<(String, String)>>()
            .len()
    }

    /// File a blocked screen record for every synapse visit `uuids`' creature
    /// carries, under `train`'s corpus identity.
    ///
    /// A run walks its own edge visits since #138, but a test that needs an
    /// epoch **already** complete before it starts stands in for the fleet host
    /// that reached them. A blocked record is the honest shape: the razor
    /// visited the edge and could propose nothing, which is coverage all the
    /// same (#93).
    fn file_blocked_synapse_screens(
        learnings_dir: &std::path::Path,
        train: &std::path::Path,
        uuids: &[&str],
    ) {
        let store = screens_store(learnings_dir, train);
        let identity = store.corpus_identity().to_string();
        for syn in &hidden_creature(uuids).synapses {
            store
                .append_screen(&crate::learnings::Screened {
                    version: crate::learnings::SCREENS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: crate::sweep::synapse_key(&syn.from_uuid, &syn.to_uuid),
                    kind: crate::learnings::SCREEN_KIND_SKIPPED.into(),
                    outcome: crate::learnings::ScreenOutcomeKind::Loser,
                    unix_secs: 1,
                    host: "t".into(),
                    corpus_identity: Some(identity.clone()),
                    blocked_reason: Some(crate::blocked::BlockedReason::MissingActivation),
                })
                .unwrap();
        }
    }

    fn coverage_json(output_dir: &std::path::Path) -> Coverage {
        let json =
            std::fs::read_to_string(output_dir.join(crate::coverage::COVERAGE_JSON_FILE)).unwrap();
        serde_json::from_str(&json).unwrap()
    }

    /// The whole artefact, epoch and cumulative figures included (Issue #102).
    fn coverage_report_json(output_dir: &std::path::Path) -> crate::coverage::CoverageReport {
        let json =
            std::fs::read_to_string(output_dir.join(crate::coverage::COVERAGE_JSON_FILE)).unwrap();
        serde_json::from_str(&json).unwrap()
    }

    /// Config for the coverage-artefact tests: one batch over four neurons.
    fn coverage_files_cfg(
        creature: std::path::PathBuf,
        train: std::path::PathBuf,
        out: std::path::PathBuf,
        learnings_dir: Option<std::path::PathBuf>,
    ) -> OckhamConfig {
        OckhamConfig {
            creature,
            training_data: train,
            output_dir: out,
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 2,
            learnings_dir,
            learnings_host: Some("t".into()),
            ..test_defaults()
        }
    }

    #[test]
    fn the_run_writes_the_coverage_description_and_json_beside_best_json() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let cfg = coverage_files_cfg(
            creature,
            train,
            tmp.path().join("out"),
            Some(tmp.path().join("learnings")),
        );
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        let text =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert!(cfg.output_dir.join("best.json").exists());
        let json =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_JSON_FILE))
                .unwrap();
        let cov: Coverage = serde_json::from_str(&json).unwrap();
        assert_eq!(cov.hidden, 4);
        assert_eq!(
            cov.checked, 2,
            "one batch of two candidates, and no visit walked past: every edge the
             batch offered is a candidate the shared engine builds (#182)"
        );
        assert_eq!(cov.synapses, 8);
        assert_eq!(
            cov.checkable, 12,
            "hidden neurons plus synapse visits (#137)"
        );
        let report: crate::coverage::CoverageReport = serde_json::from_str(&json).unwrap();
        assert_eq!(report.newly_screened, 2, "the run's own progress (#77)");
        assert_eq!(
            text,
            format!("{}\n", report.description(cfg.candidates)),
            "the text block must render the JSON figures"
        );
        assert!(
            text.starts_with("🪒 Ockham neuron screening coverage\n"),
            "{text}"
        );
        assert!(
            text.contains("unchecked: 10 remaining this epoch (~5 runs at 2/run)"),
            "{text}"
        );
        // Issue #102: the run names the epoch its percentage belongs to, in
        // both artefacts — compactly in the prose, in full in the JSON.
        let identity = report.corpus_identity.expect("the run names its epoch");
        assert_eq!(identity.len(), 16, "the JSON keeps the full identity");
        assert!(
            text.contains(&format!(
                "\nepoch:     corpus {} — coverage counts this corpus only\n",
                crate::coverage::short_epoch(&identity)
            )),
            "{text}"
        );
        assert!(text.contains("(16.7% of epoch)"), "{text}");
    }

    /// End-to-end detector for Issue #162: a mixed neuron/synapse run must
    /// report a funnel whose stages cannot be conflated, per-kind rates over
    /// its measured wall clock, and both rescan ETAs — in `coverage.json`,
    /// `coverage.txt` and `ockham report` alike.
    #[test]
    fn a_mixed_run_reports_its_screening_funnel_rates_and_rescan_eta() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let cfg = OckhamConfig {
            candidates: 6,
            max_experiments: Some(3),
            ..coverage_files_cfg(
                creature,
                train,
                tmp.path().join("out"),
                Some(tmp.path().join("learnings")),
            )
        };
        // A candidate that beats the incumbent, so the run reaches full
        // scoring and the tail of the funnel has something to count.
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        establish_run(&cfg, &scorer).unwrap();

        let report = coverage_report_json(&cfg.output_dir);
        let t = report.throughput.expect("the run reports its throughput");
        assert!(t.elapsed_ms > 0, "the rates are over measured wall clock");
        // Both kinds were walked: this is the mixed run the funnel is for.
        assert!(t.funnel.visits.neurons > 0, "{t:?}");
        assert!(t.funnel.visits.synapses > 0, "{t:?}");
        // Every visit either produced a candidate or produced nothing, and the
        // two are counted apart — the conflation this issue is about.
        assert_eq!(
            t.funnel.blocked.total + t.funnel.judged.total + t.funnel.proposed.total,
            t.funnel.visits.total,
            "{t:?}"
        );
        assert_eq!(
            t.funnel.blocked.total, 0,
            "nothing this creature carries is refused any more — the edges out \
             of `input-0` are candidates the shared engine builds (#182), so \
             the blocked stage is empty and every visit is a proposal: {t:?}"
        );
        assert!(
            t.funnel.sample_screened.total > 0
                && t.funnel.sample_screened.total <= t.funnel.proposed.total,
            "a screened candidate was first a proposed one: {t:?}"
        );
        assert!(
            t.funnel.full_scored.total > 0
                && t.funnel.full_scored.total <= t.funnel.sample_winners.total,
            "a full score follows a sampled win: {t:?}"
        );
        assert!(
            t.funnel.applied.total > 0,
            "the scripted winner was applied: {t:?}"
        );
        // The funnel head is the same measurement the `visits:` line renders,
        // never a second count of the same walk (#140, #161).
        let passes = report.passes.expect("the run reports its passes");
        assert_eq!(t.funnel.visits.total, passes.visits_run, "{t:?}");
        assert_eq!(
            t.funnel.revisits.total, passes.revisit_attempts_run,
            "{t:?}"
        );
        // Rates are the counts over the measured hours, per kind, never merged.
        let hours = t.elapsed_ms as f64 / 3_600_000.0;
        assert!(
            (t.screened_per_hour.neurons - t.funnel.sample_screened.neurons as f64 / hours).abs()
                < 1e-6,
            "{t:?}"
        );
        assert!(
            (t.visits_per_hour.synapses - t.funnel.visits.synapses as f64 / hours).abs() < 1e-6,
            "{t:?}"
        );
        assert_eq!(t.hidden, report.coverage.hidden);
        assert_eq!(t.synapses, report.coverage.synapses);
        assert!(t.visit_rescan_hours.unwrap() > 0.0, "{t:?}");
        assert!(t.scored_rescan_hours.unwrap() > 0.0, "{t:?}");

        // `coverage.txt` renders the same figures, and names every stage.
        let text =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert_eq!(text, format!("{}\n", report.description(cfg.candidates)));
        assert!(
            text.contains(&format!(
                "funnel:    neurons {} visits · {} blocked · {} judged · {} proposed · {} screened · {} scored",
                t.funnel.visits.neurons,
                t.funnel.blocked.neurons,
                t.funnel.judged.neurons,
                t.funnel.proposed.neurons,
                t.funnel.sample_screened.neurons,
                t.funnel.full_scored.neurons
            )),
            "{text}"
        );
        assert!(text.contains("funnel:    synapses "), "{text}");
        assert!(text.contains(" screened/h · synapses "), "{text}");
        assert!(text.contains("eta:       visit rescan ~"), "{text}");

        // `ockham report` reads the same snapshot back off the journal.
        let summary =
            crate::report::summarise(&[cfg.output_dir.join("experiments.jsonl")]).unwrap();
        assert_eq!(
            summary.throughput,
            Some(t),
            "report, coverage.json and coverage.txt must agree"
        );
    }

    /// End-to-end detector for Issue #74: a fully tagged creature must report
    /// its tagged neurons *inside* the denominator and screened records against
    /// them as checked — the divergence that halves the fleet's percentage if
    /// only one half of the change lands.
    #[test]
    fn a_run_over_a_fully_tagged_creature_counts_every_hidden_neuron() {
        let tmp = tempfile::tempdir().unwrap();
        let uuids = ["h_a", "h_b", "h_c", "h_d"];
        let (creature, train) = hidden_paths(tmp.path(), &uuids);
        tag_neurons(&creature, &uuids);
        let cfg = coverage_files_cfg(
            creature,
            train,
            tmp.path().join("out"),
            Some(tmp.path().join("learnings")),
        );
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        let json =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_JSON_FILE))
                .unwrap();
        let cov: Coverage = serde_json::from_str(&json).unwrap();
        assert_eq!(cov.hidden, 4);
        assert_eq!(cov.tagged, 4, "every hidden neuron carries a tag");
        assert_eq!(
            cov.checkable,
            cov.hidden + cov.synapses,
            "tagged neurons stay in the denominator, beside the synapse visits"
        );
        assert_eq!(cov.checkable, 12);
        assert_eq!(cov.checked, 2, "screened tagged UUIDs count as checked");
        assert_eq!(cov.percent(), 2.0f64 / 12.0 * 100.0);

        let text =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert!(
            text.contains("tagged:    4 carry tags, screened like any other"),
            "{text}"
        );
        // The old `skipped:` coverage line, not the `bundles: … skipped`
        // clause, which is a legitimate winner figure.
        assert!(!text.contains("skipped:"), "{text}");
    }

    /// Creature the razor can only prune one third of.
    ///
    /// `h_agg` is a `MAXIMUM` aggregate, so it can never be ablated, and `h_fed`
    /// feeds it, so it cannot be ablated either. Only `h_cut` is proposable —
    /// the shape of the production creature, where forests put an aggregate
    /// squash downstream of most hidden neurons (Issue #93).
    fn aggregate_blocked_paths(tmp: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
        let c = aggregate_blocked_creature();
        let path = tmp.join("creature.json");
        std::fs::write(&path, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let train = tmp.join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        (path, train)
    }

    /// The creature [`aggregate_blocked_paths`] writes, on its own.
    fn aggregate_blocked_creature() -> CreatureExport {
        use crate::fixtures::{creature, neuron, synapse};
        creature(
            1,
            1,
            vec![
                neuron("hidden", "h_cut", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_fed", 0.0, Some("TANH")),
                neuron("hidden", "h_agg", 0.0, Some("MAXIMUM")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_cut", 1.0),
                synapse("input-0", "h_fed", 1.0),
                synapse("input-0", "h_agg", 1.0),
                synapse("h_cut", "output-0", 1.0),
                synapse("h_fed", "h_agg", 1.0),
                synapse("h_agg", "output-0", 1.0),
            ],
        )
    }

    /// Issue #93: the counter went backwards because a visit the razor could
    /// propose nothing for filed no coverage. `checked` was pinned to the
    /// prunable minority and fell by one on every accepted cut, so the fleet
    /// reported `1417/6969` one run and `1416/7005` the next while the sweep
    /// walked the same neurons over and over.
    ///
    /// The invariant that fixed it — every visit is coverage — is asserted here
    /// on the visit a standing verdict suppresses
    /// (`a_known_failure_skip_is_checked_without_being_called_unprunable`) and
    /// on a blocked visit in `coverage::tests`. What changed in #103 is that
    /// this creature's aggregate structure is no longer blocked at all, so the
    /// run-level assertion below is that it is *proposed*.
    #[test]
    fn every_hidden_neuron_of_an_aggregate_creature_is_checked() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = aggregate_blocked_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let cfg = OckhamConfig {
            creature,
            training_data: train.clone(),
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            // One batch wide enough for every visit: three neurons and six
            // edges, all of them candidates the shared engine builds (#182).
            candidates: 9,
            learnings_dir: Some(learnings_dir.clone()),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        // Flat scorer: nothing is accepted, so the run's own coverage is the
        // only thing that moves.
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        let store = screens_store(&learnings_dir, &train);
        assert_eq!(
            screened_uuids(&store)
                .into_iter()
                .filter(|v| crate::sweep::parse_synapse_key(v).is_none())
                .collect::<Vec<String>>(),
            vec!["h_agg", "h_cut", "h_fed"],
            "one batch visited every hidden neuron, so every one is checked"
        );
        let cov = coverage_json(&cfg.output_dir);
        assert_eq!(cov.hidden, 3);
        assert_eq!(
            cov.checked, 9,
            "coverage must count the visits — the three neurons and the six edges"
        );
        assert_eq!(
            cov.checked, cov.checkable,
            "one batch reached every visit the creature carries — neurons and \
             edges alike (#137, #138)"
        );
        let text =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert!(
            text.contains("progress:  9 newly checked this run"),
            "{text}"
        );

        // A second run re-visits the same neurons and files nothing new for the
        // ones it cannot advance: the record already says the sweep has been
        // there, and repeating it every pass would grow the fleet's shared log
        // without adding a fact.
        let again = OckhamConfig {
            output_dir: tmp.path().join("out-2"),
            ..cfg.clone()
        };
        establish_run(&again, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        let second = coverage_json(&again.output_dir);
        assert_eq!(second.checked, 9, "coverage held, it did not go backwards");
    }

    /// Issue #103: the category that blocked most of a forest-heavy creature is
    /// testable now. Every neuron of the fixture that used to file a `skipped`
    /// visit is proposed as a constant substitution, screened like any other
    /// candidate, and nothing is left blocked.
    #[test]
    fn aggregate_structure_that_was_blocked_is_proposed_as_a_constant() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = aggregate_blocked_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let cfg = OckhamConfig {
            creature,
            training_data: train.clone(),
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            // One batch wide enough for every visit: three neurons and six
            // edges, all of them candidates the shared engine builds (#182).
            candidates: 9,
            learnings_dir: Some(learnings_dir.clone()),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        let store = screens_store(&learnings_dir, &train);
        let kinds: std::collections::HashMap<String, String> = store
            .load_screens()
            .unwrap()
            .into_iter()
            .map(|s| (s.uuid, s.kind))
            .collect();
        assert_eq!(kinds["h_cut"], "identity", "the exact path is unchanged");
        assert_eq!(
            kinds["h_fed"], "constant",
            "a neuron feeding an aggregate is proposable now, not blocked"
        );
        assert_eq!(
            kinds["h_agg"], "ablation",
            "the aggregate neuron itself is proposable now, not blocked — and \
             its only reader can absorb the fold, so the shared engine removes \
             it outright rather than standing a constant in its place (#182)"
        );

        let cov = coverage_json(&cfg.output_dir);
        assert_eq!(cov.checked, 9, "three neurons and six edge visits (#138)");
        // No **neuron** is blocked any more, which is what #103 changed, and
        // since #182 no edge is either: every visit this creature carries is a
        // candidate the shared engine builds.
        let blocked: Vec<String> = store
            .load_screens()
            .unwrap()
            .into_iter()
            .filter(|s| s.blocked_reason.is_some())
            .map(|s| s.uuid)
            .collect();
        assert!(
            blocked
                .iter()
                .all(|v| crate::sweep::parse_synapse_key(v).is_some()),
            "no hidden neuron is blocked on this creature now: {blocked:?}"
        );
        assert_eq!(cov.blocked, blocked.len());
        assert_eq!(cov.blocked_by_reason.total(), cov.blocked);
    }

    /// A standing full-corpus verdict is the strongest check there is, so the
    /// visit it suppresses is filed as checked but never as blocked (#93).
    #[test]
    fn a_known_failure_skip_is_checked_without_being_called_unprunable() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let corpus = crate::corpus::corpus_info(&train, &TrainingDataConfig::new(1, 1)).unwrap();
        let store = LearningsStore::new(&learnings_dir, corpus.identity, "t".into());
        store
            .append(&crate::learnings::Learning {
                version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                scan_block_records: None,
                uuid: "h_a".into(),
                kind: "identity".into(),
                outcome: Outcome::Rejected,
                unix_secs: crate::incumbent::now_unix(),
                host: "t".into(),
                full_delta: Some(-1.0),
                group: None,
            })
            .unwrap();
        let cfg = OckhamConfig {
            creature,
            training_data: train.clone(),
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 8,
            learnings_dir: Some(learnings_dir.clone()),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        let screens = screens_store(&learnings_dir, &train)
            .load_screens()
            .unwrap();
        let filed: Vec<(&str, &str)> = screens
            .iter()
            .map(|s| (s.uuid.as_str(), s.kind.as_str()))
            .collect();
        assert!(
            filed.contains(&("h_a", crate::learnings::SCREEN_KIND_KNOWN_FAILURE)),
            "the suppressed visit must still be coverage: {filed:?}"
        );
        let cov = coverage_json(&cfg.output_dir);
        assert_eq!(
            cov.checked, 6,
            "both neurons were reached, and the four edge visits beside them"
        );
        // `h_a` is checked by a standing verdict, never called unprunable: the
        // blocked population is the edge visits alone (#138).
        let blocked: Vec<&str> = screens
            .iter()
            .filter(|s| s.blocked_reason.is_some())
            .map(|s| s.uuid.as_str())
            .collect();
        assert!(
            blocked
                .iter()
                .all(|v| crate::sweep::parse_synapse_key(v).is_some()),
            "a fully scored uuid is checked, not structurally unprunable: {blocked:?}"
        );
        assert_eq!(cov.blocked, blocked.len());

        // A visit that scored nothing files **one** record however many passes
        // see it (#93): the record already says the sweep has been there, and
        // repeating it every run would grow the fleet's shared append-only log
        // without adding a fact.
        let again = OckhamConfig {
            output_dir: tmp.path().join("out-2"),
            ..cfg.clone()
        };
        establish_run(&again, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        let screens = screens_store(&learnings_dir, &train)
            .load_screens()
            .unwrap();
        assert_eq!(
            screens.iter().filter(|s| s.uuid == "h_a").count(),
            1,
            "one visit record per suppressed uuid: {screens:?}"
        );
        assert_eq!(
            coverage_json(&again.output_dir).checked,
            6,
            "coverage held, it did not go backwards"
        );
    }

    #[test]
    fn a_run_without_a_learnings_dir_writes_no_coverage_files() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let cfg = coverage_files_cfg(creature, train, tmp.path().join("out"), None);
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert!(
            !cfg.output_dir
                .join(crate::coverage::COVERAGE_TEXT_FILE)
                .exists(),
            "no screen store means no coverage state to publish"
        );
        assert!(
            !cfg.output_dir
                .join(crate::coverage::COVERAGE_JSON_FILE)
                .exists()
        );
    }

    #[test]
    fn a_blocked_coverage_write_warns_rather_than_failing_the_run() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let out = tmp.path().join("out");
        // A directory where coverage.txt belongs: the artefact cannot be
        // written, and the run must still complete.
        std::fs::create_dir_all(out.join(crate::coverage::COVERAGE_TEXT_FILE)).unwrap();
        let cfg = coverage_files_cfg(creature, train, out, Some(tmp.path().join("learnings")));
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_eq!(run.optimisation, "complete");
        assert!(
            !cfg.output_dir
                .join(crate::coverage::COVERAGE_JSON_FILE)
                .exists(),
            "the failed text write stops before the json, and neither fails the run"
        );
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(
            journal.contains(r#""record":"coverage""#),
            "coverage is still journalled: {journal}"
        );
    }

    /// Issue #87: tags are informational only, so a run that cuts a tagged
    /// neuron declares nothing about it — no declaration artefact is written,
    /// and no rendered artefact mentions one.
    #[test]
    fn a_run_that_cut_a_tagged_neuron_writes_no_declaration_artefact() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        tag_neurons(&creature, &["h_a"]);
        let learnings_dir = tmp.path().join("learnings");
        known_wins(&learnings_dir, &train, &["h_a", "h_b"]);
        let cfg = replay_cfg(creature, train, tmp.path().join("out"), learnings_dir, None);

        let run = establish_run(&cfg, &improving_scorer()).unwrap();
        assert_eq!(run.stop_reason, "replay-accepts");
        let best = std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap();
        assert!(
            !best.contains("h_a") && !best.contains("h_b"),
            "the tagged neuron is an ordinary prune candidate: {best}"
        );
        assert!(
            !cfg.output_dir.join("pruned-provenance.json").exists(),
            "a declaration artefact must never be written again"
        );
        let text =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert!(!text.contains("declared:"), "{text}");
        let json =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_JSON_FILE))
                .unwrap();
        assert!(!json.contains("taggedCut"), "{json}");
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(!journal.contains("tagged_cut"), "{journal}");
    }

    /// File one accepted learning per uuid, so replay cuts them as one bundle.
    fn known_wins(learnings_dir: &std::path::Path, train: &std::path::Path, uuids: &[&str]) {
        let store = screens_store(learnings_dir, train);
        let records: Vec<_> = uuids
            .iter()
            .enumerate()
            .map(|(i, uuid)| (*uuid, Outcome::Accepted, None, 10 + i as u64))
            .collect();
        seed_verdicts(&store, &records);
    }

    /// A scorer that prefers every candidate to the incumbent.
    fn improving_scorer() -> ScriptedScorer {
        ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        }
    }

    /// Count the hidden neurons of a written `best.json`.
    fn hidden_neurons(best: &std::path::Path) -> usize {
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(best).unwrap()).unwrap();
        v["neurons"]
            .as_array()
            .expect("neurons")
            .iter()
            .filter(|n| n["type"] == "hidden")
            .count()
    }

    /// Extract the `ockham` creature tag from a written `best.json`.
    fn ockham_tag(best: &std::path::Path) -> String {
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(best).unwrap()).unwrap();
        v["tags"]
            .as_array()
            .expect("tags")
            .iter()
            .find(|t| t["name"] == "ockham")
            .expect("ockham tag")["value"]
            .as_str()
            .unwrap()
            .to_string()
    }

    #[test]
    fn an_accept_stamps_coverage_into_the_ockham_tag() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(8),
            seed: Some(1),
            candidates: 2,
            screen_sample_rate: None,
            learnings_dir: Some(tmp.path().join("learnings")),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert!(run.accepts >= 1, "accepts={}", run.accepts);
        let best = cfg.output_dir.join("best.json");
        let tag = ockham_tag(&best);
        assert!(tag.starts_with("🪒 Ockham"), "{tag}");
        assert!(tag.contains(" · sweep "), "{tag}");
        assert!(
            tag.contains("of epoch "),
            "the subject must scope its percentage to the epoch (#102): {tag}"
        );
        assert!(
            tag.contains(&format!(
                "/{} (",
                hidden_neurons(&best) + synapse_pairs(&best)
            )),
            "denominator must be every hidden neuron, tagged included (#74), plus \
             every synapse visit (#137): {tag}"
        );
    }

    #[test]
    fn an_accept_without_a_learnings_dir_leaves_the_tag_coverage_free() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(8),
            seed: Some(1),
            candidates: 2,
            screen_sample_rate: None,
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert!(run.accepts >= 1, "accepts={}", run.accepts);
        let tag = ockham_tag(&cfg.output_dir.join("best.json"));
        assert!(tag.starts_with("🪒 Ockham"), "{tag}");
        assert!(
            !tag.contains("sweep ") && !tag.contains("epoch"),
            "no screen store means no coverage clause, not 0/0: {tag}"
        );
    }

    #[test]
    fn a_run_without_a_learnings_dir_journals_no_coverage() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 2,
            ..test_defaults()
        };
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        let journal_path = cfg.output_dir.join("experiments.jsonl");
        let journal = std::fs::read_to_string(&journal_path).unwrap();
        assert!(!journal.contains(r#""record":"coverage""#), "{journal}");
        let report = crate::report::summarise(&[&journal_path]).unwrap();
        assert_eq!(
            report.coverage_percent, None,
            "no screen store means no coverage state, not 0%"
        );
    }

    /// With unchecked-first off nothing else separates a rebuilt sweep from the
    /// walk the run just made, so the visits the run reached go to the back.
    #[test]
    fn a_rebuild_without_a_store_does_not_rewalk_what_the_run_reached() {
        let creature = crate::fixtures::creature(
            1,
            1,
            vec![
                crate::fixtures::neuron("hidden", "h_a", 0.0, Some("IDENTITY")),
                crate::fixtures::neuron("hidden", "h_b", 0.0, Some("IDENTITY")),
                crate::fixtures::neuron("hidden", "h_c", 0.0, Some("IDENTITY")),
                crate::fixtures::neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                crate::fixtures::synapse("input-0", "h_a", 1.0),
                crate::fixtures::synapse("input-0", "h_b", 1.0),
                crate::fixtures::synapse("input-0", "h_c", 1.0),
                crate::fixtures::synapse("h_a", "output-0", 1.0),
                crate::fixtures::synapse("h_b", "output-0", 1.0),
                crate::fixtures::synapse("h_c", "output-0", 1.0),
            ],
        );
        let stats = crate::stats::ActivationStats::empty();
        let build = |visited: &HashSet<String>| {
            fresh_sweep(
                &creature,
                &stats,
                9,
                crate::ordering::OrderingConfig::default(),
                false,
                &[],
                &PriorHint::none(),
                &HashMap::new(),
                visited,
            )
        };
        let plain = build(&HashSet::new()).order;
        assert!(plain.len() > 3);
        let k = 3;
        let visited: HashSet<String> = plain[..k].iter().cloned().collect();
        let rebuilt = build(&visited).order;
        assert_eq!(
            rebuilt[0], plain[k],
            "the rebuild starts past what was reached"
        );
        assert_eq!(&rebuilt[rebuilt.len() - k..], &plain[..k]);
        let mut a = rebuilt.clone();
        let mut b = plain.clone();
        a.sort();
        b.sort();
        assert_eq!(a, b, "nothing is dropped");
    }

    /// Issue #316: the sweep a run builds, under the default random ordering
    /// with no history, keeps its surviving visits in the same relative order
    /// after an unrelated neuron or edge is removed — across both kinds, with
    /// unchecked-first on or off.
    #[test]
    fn fresh_sweep_keeps_the_surviving_order_after_an_unrelated_topology_edit() {
        let full = hidden_creature(&["h_a", "h_b", "h_c", "h_d", "h_e", "h_f"]);
        let mut no_neuron = full.clone();
        no_neuron.neurons.retain(|n| n.uuid != "h_d");
        no_neuron
            .synapses
            .retain(|s| s.from_uuid != "h_d" && s.to_uuid != "h_d");
        let mut no_edge = full.clone();
        no_edge
            .synapses
            .retain(|s| !(s.from_uuid == "input-0" && s.to_uuid == "h_b"));
        let stats = crate::stats::ActivationStats::empty();
        let build = |c: &CreatureExport, seed: u64, unchecked_first: bool| {
            fresh_sweep(
                c,
                &stats,
                seed,
                crate::ordering::OrderingConfig::default(),
                unchecked_first,
                &[],
                &PriorHint::none(),
                &HashMap::new(),
                &HashSet::new(),
            )
            .order
        };
        for seed in 0..30u64 {
            for unchecked_first in [false, true] {
                let before = build(&full, seed, unchecked_first);
                for edited in [&no_neuron, &no_edge] {
                    let after = build(edited, seed, unchecked_first);
                    let kept: Vec<String> = before
                        .iter()
                        .filter(|v| after.contains(v))
                        .cloned()
                        .collect();
                    assert_eq!(
                        kept, after,
                        "seed {seed} unchecked_first={unchecked_first}: survivors reordered"
                    );
                }
            }
        }
    }

    /// Issue #135 puts every synapse in the seeded pool and Issue #138 walks
    /// them: the sweep the run actually builds carries the edge half of the
    /// permutation its identity names, so an edge cut can be proposed at all.
    #[test]
    fn the_run_walks_synapse_visits_beside_the_neuron_ones() {
        let creature = crate::fixtures::creature(
            1,
            1,
            vec![
                crate::fixtures::neuron("hidden", "h_a", 0.0, Some("IDENTITY")),
                crate::fixtures::neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                crate::fixtures::synapse("input-0", "h_a", 1.0),
                crate::fixtures::synapse("h_a", "output-0", 1.0),
            ],
        );
        let stats = crate::stats::ActivationStats::empty();
        let pooled = Sweep::with_ordering(
            &creature,
            &stats,
            5,
            crate::ordering::OrderingConfig::default(),
        );
        assert!(
            pooled
                .order
                .iter()
                .any(|v| crate::sweep::parse_synapse_key(v).is_some()),
            "the sweep pool holds synapse visits: {:?}",
            pooled.order
        );

        let walked = fresh_sweep(
            &creature,
            &stats,
            5,
            crate::ordering::OrderingConfig::default(),
            false,
            &[],
            &PriorHint::none(),
            &HashMap::new(),
            &HashSet::new(),
        );
        assert_eq!(
            walked.order, pooled.order,
            "the run walks the whole seeded pool, edges included (#138)"
        );
        assert_eq!(
            walked
                .order
                .iter()
                .filter(|v| crate::sweep::parse_synapse_key(v).is_some())
                .count(),
            2,
            "both edge visits are walked: {:?}",
            walked.order
        );
        // Nothing is put aside any more, so the journal reports no deferral.
        assert_eq!(walked.synapse_visits_deferred, 0);
    }

    /// The journal states that nothing was put aside, so a reader can tell a
    /// run that walked the whole permutation from a pre-#138 one that did not.
    #[test]
    fn the_journal_states_that_no_synapse_visit_was_deferred() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 4,
            ..test_defaults()
        };
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(
            journal.contains(r#""synapse_visits_deferred":0"#),
            "the run walks every synapse visit, so none is put aside: {journal}"
        );
    }

    #[test]
    fn screening_disabled_still_files_a_record_for_every_candidate() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let cfg = OckhamConfig {
            creature,
            training_data: train.clone(),
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            learnings_dir: Some(learnings_dir.clone()),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_eq!(run.accepts, 0);

        let store = screens_store(&learnings_dir, &train);
        assert_eq!(
            screened_uuids(&store),
            vec![
                "h_a".to_string(),
                "h_b".to_string(),
                crate::sweep::synapse_key("h_a", "output-0"),
                crate::sweep::synapse_key("h_b", "output-0"),
                crate::sweep::synapse_key("input-0", "h_a"),
                crate::sweep::synapse_key("input-0", "h_b"),
            ],
            "candidates that reach full scoring are checked too, edges included"
        );

        let journal_path = cfg.output_dir.join("experiments.jsonl");
        let journal = std::fs::read_to_string(&journal_path).unwrap();
        assert!(
            !journal.contains(r#""record":"screen""#),
            "no sampled scorer call happened: {journal}"
        );
        let report = crate::report::summarise(&[&journal_path]).unwrap();
        assert_eq!(report.screen_calls, 0);
        assert_eq!(report.screened, 6);
    }

    #[test]
    fn a_failed_screen_files_no_screen_records() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d", "h_e"]);
        let learnings_dir = tmp.path().join("learnings");
        let cfg = OckhamConfig {
            creature,
            training_data: train.clone(),
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            seed: Some(1),
            candidates: 1,
            learnings_dir: Some(learnings_dir.clone()),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            fail_sample_with: Some("screen exploded".into()),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert_eq!(run.stop_reason, "scorer-failures");

        // Nothing is filed at all. Every visit of this creature is a candidate
        // the shared engine builds (#182), so none is refused outright, and a
        // candidate whose screen errored was never checked.
        let store = screens_store(&learnings_dir, &train);
        let filed = store.load_screens().unwrap();
        assert!(
            filed.is_empty(),
            "candidates whose screen errored were never checked: {filed:?}"
        );
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert_eq!(
            journal.matches(r#""record":"screened""#).count(),
            0,
            "a failed screen is not coverage: {journal}"
        );
    }

    #[test]
    fn omitted_learnings_dir_files_no_screen_records() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(2),
            seed: Some(1),
            candidates: 8,
            ..test_defaults()
        };
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_eq!(run.accepts, 0);
        let stray: Vec<std::path::PathBuf> = std::fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("screens") || n == "learnings")
            })
            .collect();
        assert!(stray.is_empty(), "{stray:?}");
        assert!(!cfg.output_dir.join("learnings").exists());
    }

    // ---- Issue #54: the cap stops gating bundle construction ---------------

    #[test]
    fn the_full_scoring_line_no_longer_conflates_individuals_with_bundles() {
        assert_eq!(
            full_scoring_line(Some(8), 38, 0),
            "full-scoring 8 of 38 sampled winners individually; bundling all 38"
        );
        assert_eq!(
            full_scoring_line(None, 38, 0),
            "full-scoring 38 sampled winners plus bundles"
        );
        assert_eq!(
            full_scoring_line(None, 38, 21),
            "full-scoring 38 sampled winners individually; bundling all 59 (21 carried)"
        );
        // A cap larger than the winner list caps nothing.
        assert_eq!(
            full_scoring_line(Some(99), 38, 0),
            "full-scoring 38 sampled winners plus bundles"
        );
        for line in [
            full_scoring_line(Some(8), 38, 0),
            full_scoring_line(None, 38, 21),
        ] {
            assert!(!line.contains("keeping top"), "{line}");
        }
    }

    // ---- Issue #56: confirmed winners are carried between batches ----------

    fn member(uuid: &str, delta: f64) -> BundleMember {
        BundleMember {
            uuid: uuid.into(),
            kind: CandidateKind::Identity,
            delta,
        }
    }

    fn stats_of(creature: &CreatureExport) -> ActivationStats {
        crate::stats::ActivationStats {
            format_version: crate::stats::STATS_FORMAT_VERSION,
            creature_checksum: "t".into(),
            corpus_identity: "c".into(),
            record_count: 1,
            corpus_record_count: 1,
            sample: crate::stats::SampleSpec::full(),
            stopped_early: false,
            scan_ms: 0,
            from_cache: false,
            inputs: Vec::new(),
            probes: Vec::new(),
            neurons: creature
                .neurons
                .iter()
                .enumerate()
                .filter(|(_, n)| n.neuron_type == "hidden")
                .map(|(i, n)| crate::stats::NeuronStats {
                    uuid: n.uuid.clone(),
                    neuron_index: i,
                    count: 1,
                    mean: 0.0,
                    variance: 0.0,
                    std_dev: 0.0,
                    mean_abs: 0.0,
                    min: 0.0,
                    max: 0.0,
                })
                .collect(),
        }
    }

    #[test]
    fn a_pool_member_the_incumbent_no_longer_carries_is_dropped() {
        let creature = hidden_creature(&["h_a", "h_b"]);
        let stats = stats_of(&creature);
        let pool = vec![
            member("h_a", 3e-6),
            member("gone", 9e-6),
            member("h_b", 1e-6),
        ];
        let standing = standing_pool(&pool, &creature, &stats, MergeIndex::empty());
        assert_eq!(
            standing.iter().map(|m| m.uuid.as_str()).collect::<Vec<_>>(),
            vec!["h_a", "h_b"],
            "a stale cut leaves rather than voiding every plan it joins"
        );
        assert!(standing_pool(&[], &creature, &stats, MergeIndex::empty()).is_empty());
    }

    /// Build a `FullOutcome` whose individuals carry the given deltas.
    fn outcome_with(individuals: &[(&str, f64)], winner: Option<&str>) -> FullOutcome {
        let candidate = |uuid: &str, delta: f64| crate::promote::FullCandidate {
            stem: uuid.into(),
            kind: "individual",
            uuids: vec![uuid.into()],
            score: 0.5 + delta,
            error: 0.5,
            complexity_penalty: 0.0,
            after: crate::ablation::StructureSnapshot::of(&hidden_creature(&["h_a"])),
            delta,
        };
        FullOutcome {
            incumbent_score: 0.5,
            incumbent_error: 0.5,
            individuals: individuals
                .iter()
                .map(|(uuid, delta)| candidate(uuid, *delta))
                .collect(),
            bundles: Vec::new(),
            groups: Vec::new(),
            sample_false_positives: Vec::new(),
            winner: winner.map(|uuid| LocalWinner {
                candidate: candidate(uuid, 0.3),
                checksum: "c".into(),
                creature: hidden_creature(&["h_a"]),
            }),
            full_ms: 10,
            confirm_ms: None,
            skipped_bundles: 0,
            dropped_individuals: 0,
            dropped_bundles: 0,
            capped_plans: 0,
        }
    }

    /// Issue #108: a member of a winning group was also screened on its own in
    /// the same cohort and lost its own full score. The individual verdict must
    /// record that loss — filing it as an accepted win would let replay try the
    /// neuron alone on evidence that was only ever about its neighbours.
    #[test]
    fn a_winning_group_does_not_accept_its_members_individual_verdicts() {
        let creature = hidden_creature(&["h_a", "h_b"]);
        let stats = stats_of(&creature);
        let mut sweep = Sweep::new(&creature, 1);
        let (candidates, _) = sweep.fill_batch(&creature, &stats, 4);
        let solo = candidates
            .into_iter()
            .find(|c| c.uuid == "h_a")
            .expect("h_a proposes on its own");
        let sampled = vec![crate::promote::sampled(solo, 0.9, 0.5)];

        let group = crate::promote::FullCandidate {
            stem: "g000".into(),
            kind: "group",
            uuids: vec!["h_a".into(), "h_b".into()],
            score: 0.8,
            error: 0.5,
            complexity_penalty: 0.0,
            after: crate::ablation::StructureSnapshot::of(&creature),
            delta: 0.3,
        };
        let mut full = outcome_with(&[("h_a", -1.0)], None);
        full.groups = vec![group.clone()];
        full.winner = Some(LocalWinner {
            candidate: group,
            checksum: "c".into(),
            creature: creature.clone(),
        });

        let mut known = Vec::new();
        file_full_outcome(None, &mut known, &sampled, &full, None);
        let solo_verdict = known
            .iter()
            .find(|l| l.uuid == "h_a" && l.group.is_none())
            .expect("the individual candidate was scored, so it has a verdict");
        assert_eq!(
            solo_verdict.outcome,
            Outcome::Rejected,
            "h_a lost on its own; the group's win is not its win"
        );
        assert_eq!(solo_verdict.full_delta, Some(-1.0));
        // And the group itself is filed as accepted, keyed on its membership.
        let group_verdicts: Vec<&crate::learnings::Learning> =
            known.iter().filter(|l| l.group.is_some()).collect();
        assert_eq!(group_verdicts.len(), 2, "{group_verdicts:?}");
        assert!(
            group_verdicts
                .iter()
                .all(|l| l.outcome == Outcome::Accepted && l.full_delta == Some(0.3))
        );
    }

    /// Issue #136: a visit key filed without the candidate that built it keeps
    /// the kind its key names. An edge cut recorded as an `ablation` would be a
    /// synapse key wearing a neuron transform's label, and replay would rebuild
    /// it as a different cut entirely.
    #[test]
    fn a_synapse_key_filed_without_its_candidate_keeps_the_synapse_kind() {
        let key = crate::sweep::synapse_key("h_a", "h_b");
        assert_eq!(assumed_kind(&key), CandidateKind::Synapse);
        assert_eq!(
            assumed_kind("h_a"),
            CandidateKind::Ablation,
            "a neuron uuid keeps the single-neuron default"
        );

        // Through the pool: no sampled winner names this visit, so the kind is
        // read off the key.
        let mut pool = Vec::new();
        update_pool(&mut pool, &[], &outcome_with(&[(&key, 9e-6)], None), 1e-6);
        assert_eq!(pool.len(), 1, "{pool:?}");
        assert_eq!(pool[0].kind, CandidateKind::Synapse);

        // And through a winning bundle's member verdicts.
        let mut known = Vec::new();
        let winner = crate::promote::FullCandidate {
            stem: "b000".into(),
            kind: "bundle",
            uuids: vec![key.clone()],
            score: 0.9,
            error: 0.5,
            complexity_penalty: 0.0,
            after: crate::ablation::StructureSnapshot::of(&hidden_creature(&["h_a", "h_b"])),
            delta: 0.2,
        };
        let mut full = outcome_with(&[], None);
        full.winner = Some(LocalWinner {
            candidate: winner,
            checksum: "c".into(),
            creature: hidden_creature(&["h_a", "h_b"]),
        });
        file_full_outcome(None, &mut known, &[], &full, None);
        let filed = known
            .iter()
            .find(|l| l.uuid == key)
            .expect("the bundle member is filed");
        assert_eq!(filed.kind, "synapse");
        assert_eq!(filed.outcome, Outcome::Accepted);
    }

    #[test]
    fn the_pool_keeps_confirmed_winners_and_forgets_the_rest() {
        let mut pool = Vec::new();
        update_pool(
            &mut pool,
            &[],
            &outcome_with(&[("h_a", 3e-6), ("h_b", 9e-6), ("h_c", -1.0)], Some("h_a")),
            1e-6,
        );
        assert_eq!(
            pool.iter().map(|m| m.uuid.as_str()).collect::<Vec<_>>(),
            vec!["h_b"],
            "the applied cut and the loser both leave; the confirmed one stays"
        );

        // A later cohort measures h_b as a loser: the latest verdict wins and
        // the old delta must not resurrect it.
        update_pool(&mut pool, &[], &outcome_with(&[("h_b", -1.0)], None), 1e-6);
        assert!(pool.is_empty(), "{pool:?}");
    }

    #[test]
    fn the_pool_holds_one_entry_per_uuid_and_drops_the_weakest_on_overflow() {
        let mut pool = Vec::new();
        let many: Vec<(String, f64)> = (0..MAX_CONFIRMED_POOL + 4)
            .map(|i| (format!("h{i:03}"), 1e-3 + i as f64 * 1e-4))
            .collect();
        let refs: Vec<(&str, f64)> = many.iter().map(|(u, d)| (u.as_str(), *d)).collect();
        update_pool(&mut pool, &[], &outcome_with(&refs, None), 1e-6);
        assert_eq!(pool.len(), MAX_CONFIRMED_POOL);
        assert!(
            pool.iter().all(|m| m.uuid != "h000"),
            "the weakest members are the ones dropped"
        );

        // Re-filing the same uuids must not duplicate them.
        update_pool(&mut pool, &[], &outcome_with(&refs[..4], None), 1e-6);
        let unique: HashSet<&str> = pool.iter().map(|m| m.uuid.as_str()).collect();
        assert_eq!(unique.len(), pool.len());
    }

    /// Hidden neurons in a written cohort creature.
    fn hidden_in(path: &std::path::Path) -> usize {
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        v["neurons"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|n| n["type"] == "hidden")
            .count()
    }

    /// Cohort file stems of one kind (`i` or `b`) written under `dir`.
    fn cohort_stems(dir: &std::path::Path, prefix: char) -> Vec<String> {
        let mut out: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                e.path()
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(str::to_string)
            })
            .filter(|s| s.starts_with(prefix))
            .collect();
        out.sort();
        out
    }

    /// Two batches over parallel hidden neurons, one accept per batch.
    fn carried_winner_run(tmp: &std::path::Path) -> (OckhamConfig, BaselineRun) {
        // `TANH` relays: the tests below count cuts per bundle, so one accept
        // must remove one neuron rather than splice every relay away.
        let (creature, train) =
            hidden_paths_with(tmp, &["h_a", "h_b", "h_c", "h_d", "h_e", "h_f"], "TANH");
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(2),
            // Chosen so batch two's own pair is not an overlapping node/edge cut
            // of one neuron, which would leave no second bundle plan (#316).
            seed: Some(5),
            candidates: 2,
            screen_sample_rate: None,
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        (cfg, run)
    }

    #[test]
    fn a_confirmed_winner_from_batch_one_joins_batch_twos_bundles() {
        let tmp = tempfile::tempdir().unwrap();
        let (cfg, run) = carried_winner_run(tmp.path());
        assert!(run.accepts >= 1, "accepts={}", run.accepts);

        // A batch of `candidates` winners emits exactly **one** bundle plan of
        // its own — the pair. A second plan can only be built from a wider
        // member list, which is the carried pool joining in. Counted in plans
        // rather than in hidden neurons because a member may be an edge cut,
        // which removes no neuron of its own (#138).
        let second = run.workspace.join("full-2");
        let bundles: Vec<String> = cohort_stems(&second, 'b')
            .into_iter()
            .filter(|stem| stem != "baseline")
            .collect();
        assert!(
            bundles.len() >= 2,
            "a bundle plan beyond the batch's own pair can only come from the \
             carried pool: {bundles:?} from {} candidates",
            cfg.candidates
        );
    }

    #[test]
    fn carried_winners_are_never_re_scored_as_individuals() {
        let tmp = tempfile::tempdir().unwrap();
        let (cfg, _) = carried_winner_run(tmp.path());
        let workspace = cfg.output_dir.join("workspace");
        for batch in ["full-1", "full-2"] {
            let dir = workspace.join(batch);
            assert!(
                cohort_stems(&dir, 'i').len() <= cfg.candidates,
                "the individual cohort must stay this batch's fresh winners: {:?}",
                cohort_stems(&dir, 'i')
            );
        }
    }

    #[test]
    fn the_pool_starts_empty_so_the_first_batch_bundles_only_its_own_winners() {
        let tmp = tempfile::tempdir().unwrap();
        let (cfg, run) = carried_winner_run(tmp.path());
        let first = run.workspace.join("full-1");
        let baseline = hidden_in(&first.join("baseline.json"));
        for stem in cohort_stems(&first, 'b') {
            let cuts = baseline - hidden_in(&first.join(format!("{stem}.json")));
            assert!(
                cuts <= cfg.candidates,
                "cross-run memory is the learnings cache's job, not the pool's: {cuts}"
            );
        }
    }

    // ---- Issue #57: replay seeks the creature carrying the most winners ----

    /// Seed one learnings record per `(uuid, outcome, full_delta)`.
    fn seed_verdicts(store: &LearningsStore, records: &[(&str, Outcome, Option<f64>, u64)]) {
        for (uuid, outcome, full_delta, unix_secs) in records {
            store
                .append(&crate::learnings::Learning {
                    version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: (*uuid).into(),
                    kind: "identity".into(),
                    outcome: *outcome,
                    unix_secs: *unix_secs,
                    host: "t".into(),
                    full_delta: *full_delta,
                    group: None,
                })
                .unwrap();
        }
    }

    /// Config for the replay tests: two hidden neurons, a seeded cache.
    fn replay_cfg(
        creature: std::path::PathBuf,
        train: std::path::PathBuf,
        out: std::path::PathBuf,
        learnings_dir: std::path::PathBuf,
        max_full: Option<usize>,
    ) -> OckhamConfig {
        OckhamConfig {
            creature,
            training_data: train,
            output_dir: out,
            timeout: Duration::from_secs(30),
            max_experiments: Some(8),
            seed: Some(1),
            candidates: 8,
            screen_sample_rate: None,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            max_full,
            ..test_defaults()
        }
    }

    #[test]
    fn a_confirmed_but_unapplied_cut_is_replayed() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        // Neither was ever applied: both lost their cohort to a better
        // candidate, and before Issue #52 both were poison for seven days.
        seed_verdicts(
            &store,
            &[
                ("h_a", Outcome::Rejected, Some(2e-6), 10),
                ("h_b", Outcome::Rejected, Some(9e-6), 20),
            ],
        );
        let cfg = replay_cfg(creature, train, tmp.path().join("out"), learnings_dir, None);
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run(&cfg, &scorer).unwrap();
        assert_eq!(run.stop_reason, "replay-accepts");
        let best = std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap();
        assert!(best.contains("replay-bundle"), "{best}");
        assert!(!best.contains("h_a") && !best.contains("h_b"), "{best}");
    }

    /// Issue #101: a cut an older corpus epoch confirmed is replayed against the
    /// corpus in hand as a hypothesis, and the current scorer accepts it. The
    /// verdict filed is this corpus's own — the acceptance is a current-corpus
    /// result, never the old epoch's verdict carried forward.
    #[test]
    fn a_historical_winner_is_replayed_and_the_current_corpus_accepts_it() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        seed_prior_corpus(&learnings_dir, "h_a", Outcome::Accepted, 10);
        let store = screens_store(&learnings_dir, &train);
        assert!(
            store.load().unwrap().is_empty(),
            "the new epoch opens with no verdict of its own about h_a"
        );

        let cfg = replay_cfg(creature, train, tmp.path().join("out"), learnings_dir, None);
        let run = establish_run(&cfg, &improving_scorer()).unwrap();

        assert_eq!(run.stop_reason, "replay-accepts");
        assert!(
            run.workspace.join("replay-1").is_dir(),
            "the historical winner must be re-scored against this corpus"
        );
        let best = std::fs::read_to_string(cfg.output_dir.join("best.json")).unwrap();
        assert!(!best.contains("h_a"), "{best}");
        let filed = store.load().unwrap();
        assert!(
            filed
                .iter()
                .any(|l| l.uuid == "h_a" && l.outcome == Outcome::Accepted),
            "the accept is filed under the corpus that measured it: {filed:?}"
        );
    }

    /// The other half of Issue #101: the same historical winner is replayed, the
    /// current corpus scores it and says no. Nothing is cut, and this corpus's
    /// own rejection is what stands — history proposed, it did not decide.
    /// A historical hypothesis bundled with this corpus's own win is judged on
    /// current-corpus measurements, never on the old epoch's word: when the
    /// combined plan misses, the probe path measures every member individually
    /// against the corpus in hand and files it on that measurement (#57, #101).
    #[test]
    fn a_bundled_historical_hypothesis_is_measured_against_this_corpus() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_verdicts(&store, &[("h_a", Outcome::Accepted, None, 10)]);
        seed_prior_corpus(&learnings_dir, "h_b", Outcome::Accepted, 10);

        let cfg = replay_cfg(creature, train, tmp.path().join("out"), learnings_dir, None);
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        assert_eq!(run.accepts, 0, "a flat scorer accepts neither member");
        let filed = store.load().unwrap();
        let historical = filed
            .iter()
            .rfind(|l| l.uuid == "h_b")
            .expect("the historical member is judged here");
        assert_eq!(historical.outcome, Outcome::Rejected);
        assert!(
            historical.full_delta.is_some(),
            "its own delta was measured against this corpus: {historical:?}"
        );
    }

    #[test]
    fn a_historical_winner_the_current_corpus_rejects_is_not_cut() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        seed_prior_corpus(&learnings_dir, "h_a", Outcome::Accepted, 10);
        let store = screens_store(&learnings_dir, &train);

        let cfg = OckhamConfig {
            max_experiments: Some(1),
            ..replay_cfg(creature, train, tmp.path().join("out"), learnings_dir, None)
        };
        // A candidate that scores exactly the incumbent wins nothing.
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        assert_eq!(
            run.accepts, 0,
            "an old epoch's win cannot accept a cut here"
        );
        assert_ne!(run.stop_reason, "replay-accepts");
        assert!(
            run.workspace.join("replay-1").is_dir(),
            "it was still tried"
        );
        let filed = store.load().unwrap();
        assert!(
            filed
                .iter()
                .any(|l| l.uuid == "h_a" && l.outcome == Outcome::Rejected),
            "this corpus's own verdict is what the fleet keeps: {filed:?}"
        );
    }

    /// A historical **failure** is not a hypothesis, and it suppresses nothing:
    /// the run replays nothing and screens the neuron on its merits (#101).
    #[test]
    fn a_historical_failure_is_replayed_by_nothing_and_suppresses_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        seed_prior_corpus(&learnings_dir, "h_a", Outcome::Rejected, 10);
        let store = screens_store(&learnings_dir, &train);

        let cfg = OckhamConfig {
            max_experiments: Some(1),
            ..replay_cfg(creature, train, tmp.path().join("out"), learnings_dir, None)
        };
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        assert!(
            !run.workspace.join("replay-1").exists(),
            "an old failure is no hypothesis to replay"
        );
        assert!(
            screened_uuids(&store).contains(&"h_a".to_string()),
            "and it is still screened this epoch rather than skipped"
        );
    }

    /// `--old-corpus-first=false` turns the whole historical channel off, replay
    /// included: the run sees only what this corpus has measured.
    #[test]
    fn old_corpus_first_off_replays_no_history() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        seed_prior_corpus(&learnings_dir, "h_a", Outcome::Accepted, 10);

        let cfg = OckhamConfig {
            old_corpus_first: Some(false),
            ..replay_cfg(creature, train, tmp.path().join("out"), learnings_dir, None)
        };
        let run = establish_run(&cfg, &improving_scorer()).unwrap();

        assert!(
            !run.workspace.join("replay-1").exists(),
            "with the priority off nothing historical is replayed"
        );
    }

    #[test]
    fn a_measured_loss_is_still_not_replayed() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_verdicts(
            &store,
            &[
                (
                    "h_a",
                    Outcome::Rejected,
                    Some(-1.0),
                    crate::incumbent::now_unix(),
                ),
                ("h_b", Outcome::Rejected, None, crate::incumbent::now_unix()),
            ],
        );
        let cfg = OckhamConfig {
            max_experiments: Some(1),
            ..replay_cfg(creature, train, tmp.path().join("out"), learnings_dir, None)
        };
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_ne!(run.stop_reason, "replay-accepts");
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(
            journal.contains(r#""record":"batch""#),
            "the run went to the sweep rather than replaying failures: {journal}"
        );
    }

    /// `--max-full` is an individual-scoring cap for the search loop; sizing a
    /// replay probe with it was always a conflation (Issue #57).
    #[test]
    fn a_replay_probe_is_not_sized_by_max_full() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c"]);
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        seed_verdicts(
            &store,
            &[
                ("h_a", Outcome::Accepted, None, 10),
                ("h_b", Outcome::Accepted, None, 20),
                ("h_c", Outcome::Accepted, None, 30),
            ],
        );
        let cfg = replay_cfg(
            creature,
            train,
            tmp.path().join("out"),
            learnings_dir,
            Some(1),
        );
        // Every plan scores exactly the incumbent, so the combined bundle and
        // every shrink step miss and the probes run.
        let run = establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_eq!(run.accepts, 0);
        let probe = run.workspace.join("replay-2");
        assert!(
            probe.is_dir(),
            "a missed replay cohort must fall back to individual probes"
        );
        assert_eq!(
            cohort_stems(&probe, 'i').len(),
            3,
            "all three known wins are probed despite --max-full 1"
        );
    }

    #[test]
    fn a_missed_replay_bundle_shrinks_before_it_probes() {
        let tmp = tempfile::tempdir().unwrap();
        let uuids: Vec<String> = (0..6).map(|i| format!("h_{i}")).collect();
        let refs: Vec<&str> = uuids.iter().map(String::as_str).collect();
        let (creature, train) = hidden_paths(tmp.path(), &refs);
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        let records: Vec<(&str, Outcome, Option<f64>, u64)> = refs
            .iter()
            .enumerate()
            .map(|(i, u)| (*u, Outcome::Accepted, None, 10 + i as u64))
            .collect();
        seed_verdicts(&store, &records);
        let cfg = replay_cfg(creature, train, tmp.path().join("out"), learnings_dir, None);
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();

        let combined = cfg.output_dir.join("workspace").join("replay-1");
        let baseline = hidden_in(&combined.join("baseline.json"));
        let mut cuts: Vec<usize> = cohort_stems(&combined, 'b')
            .iter()
            .map(|stem| baseline - hidden_in(&combined.join(format!("{stem}.json"))))
            .collect();
        cuts.sort_unstable();
        assert_eq!(cuts.last(), Some(&6), "the combined plan is tried");
        assert!(
            cuts.len() > 1,
            "a shrink step must share the cohort with it: {cuts:?}"
        );
        assert!(cuts.len() <= crate::promote::MAX_REPLAY_PLANS, "{cuts:?}");
    }

    // ---- Issue #58: the cohort is sized to the wall clock ------------------

    #[test]
    fn the_cost_estimate_comes_from_observed_full_timings() {
        let mut cost = CostModel::new(Some(0.01), 1.0);
        assert_eq!(cost.per_creature_ms(), None, "nothing measured yet");
        assert_eq!(
            cost.cohort_budget(Duration::from_secs(600)),
            CohortBudget::Unmeasured
        );

        // A screen stands in until the first full cohort: 100ms per creature
        // over a 1% sample is roughly 10s per creature on the full corpus.
        cost.observe_screen(1_000, 10);
        let fallback = cost.per_creature_ms().unwrap();
        assert!((fallback - 15_000.0).abs() < 1.0, "{fallback}");
        assert_eq!(
            cost.cohort_budget(Duration::from_secs(600)),
            CohortBudget::Entries(29),
            "a first batch with no full timing still launches a bounded cohort"
        );

        // The first real cohort replaces it outright, later ones smooth in.
        cost.observe_full(4_000, 3);
        assert_eq!(cost.per_creature_ms(), Some(1_000.0));
        cost.observe_full(40_000, 3);
        let smoothed = cost.per_creature_ms().unwrap();
        assert!(
            smoothed > 1_000.0 && smoothed < 10_000.0,
            "one anomalous cohort must not become the estimate: {smoothed}"
        );
    }

    #[test]
    fn the_cohort_is_sized_to_the_budget_with_a_check_in_reserve() {
        let mut cost = CostModel::new(Some(0.01), 1.0);
        cost.observe_full(11_000, 10);
        assert_eq!(cost.per_creature_ms(), Some(1_000.0));
        // 100s left, a quarter reserved for applying the win: 75 creatures,
        // one of which is the incumbent baseline.
        assert_eq!(
            cost.cohort_budget(Duration::from_secs(100)),
            CohortBudget::Entries(74)
        );
        assert_eq!(
            cost.cohort_budget(Duration::from_secs(1)),
            CohortBudget::TooSmall,
            "a cohort that cannot finish must never be started"
        );
    }

    /// Issue #310: in cohort mode the ordinary confirmation runs after the
    /// cohort, so the cohort may not be sized to the whole budget.
    #[test]
    fn a_cohort_mode_budget_pays_for_the_ordinary_confirmation() {
        let mut plain = CostModel::new(Some(0.01), 1.0);
        plain.observe_full(1_000, 9);
        assert_eq!(plain.per_creature_ms(), Some(100.0));
        let mut cohort = plain;
        cohort.confirms = true;
        // Before one has run, the confirmation is two baseline-priced creatures.
        cohort.observe_baseline(2_000);
        assert_eq!(cohort.confirm_reserve_ms(), 4_000.0);
        // Once measured, the measurement stands in.
        cohort.observe_confirm(30_000);
        assert_eq!(cohort.confirm_reserve_ms(), 30_000.0);
        assert_eq!(plain.confirm_reserve_ms(), 0.0, "ordinary mode has none");

        // 100s left: 75s after the apply reserve, 45s once the confirmation is
        // paid for, so 450 creatures instead of 750.
        assert_eq!(
            plain.cohort_budget(Duration::from_secs(100)),
            CohortBudget::Entries(749)
        );
        assert_eq!(
            cohort.cohort_budget(Duration::from_secs(100)),
            CohortBudget::Entries(449)
        );
        // 40s left cannot pay for a 30s confirmation and a cohort: the win is
        // left for the next run rather than overrunning the deadline.
        assert_eq!(
            cohort.cohort_budget(Duration::from_secs(40)),
            CohortBudget::TooSmall
        );
        assert_ne!(
            plain.cohort_budget(Duration::from_secs(40)),
            CohortBudget::TooSmall
        );
    }

    #[test]
    fn a_starved_run_stops_before_launching_a_cohort_it_cannot_finish() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            // Enough to score the baseline and one screen, nowhere near enough
            // for a full cohort at the cost that screen implies.
            timeout: Duration::from_secs(2),
            seed: Some(1),
            candidates: 4,
            screen_sample_rate: Some(0.01),
            ..test_defaults()
        };
        // Spent on an injected clock, not slept (Issue #214): this asserts a
        // budget decision, so it must not race a real deadline either.
        let clock = ManualClock::new();
        let scorer = ScriptedScorer {
            delay_per_creature: Duration::from_millis(100),
            clock: Some(clock.clone()),
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let run = establish_run_with_clock(&cfg, &scorer, &clock).unwrap();
        assert_eq!(run.stop_reason, "budget");
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(
            !journal.contains(r#""record":"full""#),
            "no cohort may be launched: {journal}"
        );
    }

    /// A scorer in cohort mode on the injected clock: cohort-mode calls cost
    /// `cohort_delay` per creature, and the ordinary scorer it hands back for
    /// the confirmation costs `ordinary_delay` per creature (Issue #310).
    struct CohortClockScorer {
        clock: ManualClock,
        cohort_delay: Duration,
        ordinary_delay: Duration,
        /// This is the ordinary scorer (no further cohort mode).
        ordinary: bool,
        /// Whether `without_cohort` hands an ordinary scorer back at all.
        cohort_mode: bool,
    }

    impl crate::scorer::DirectoryScorer for CohortClockScorer {
        fn score_directory(
            &self,
            creature_dir: &std::path::Path,
            training_dir: &std::path::Path,
            mode: crate::scorer::ScorerMode,
        ) -> Result<
            std::collections::BTreeMap<String, crate::scorer::ScoreResult>,
            crate::scorer::ScorerError,
        > {
            // The opening baseline holds one creature in both modes, so it is
            // charged at the ordinary delay in both: the control arm pays the
            // same 8s baseline as the cohort arm, and the two differ only by
            // the confirmation reserve.
            let lone = std::fs::read_dir(creature_dir)
                .map(|rd| {
                    rd.flatten()
                        .filter(|e| e.path().extension().and_then(|e| e.to_str()) == Some("json"))
                        .count()
                })
                .unwrap_or(0)
                == 1;
            ScriptedScorer {
                delay_per_creature: if self.ordinary || lone {
                    self.ordinary_delay
                } else {
                    self.cohort_delay
                },
                clock: Some(self.clock.clone()),
                baseline_score: 0.50,
                candidate_score: Some(0.80),
                ..ScriptedScorer::ok(0.50, 0.50)
            }
            .score_directory(creature_dir, training_dir, mode)
        }

        fn identity(&self) -> String {
            "cohort-clock".into()
        }

        fn without_cohort(&self) -> Option<Box<dyn crate::scorer::DirectoryScorer>> {
            (self.cohort_mode && !self.ordinary).then(|| {
                Box::new(CohortClockScorer {
                    clock: self.clock.clone(),
                    ordinary: true,
                    ..*self
                }) as Box<dyn crate::scorer::DirectoryScorer>
            })
        }
    }

    /// Whether a run launched a full cohort. The opening baseline costs
    /// `ordinary_delay` in both modes (it holds one creature), so the control
    /// arm pays the same baseline as the cohort arm; only the cohort arm also
    /// prices the ordinary confirmation of a win.
    fn cohort_clock_run_launches_a_cohort(ordinary_delay: Duration, cohort_mode: bool) -> bool {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(20),
            seed: Some(1),
            candidates: 4,
            screen_sample_rate: Some(0.01),
            exact_cleanup: true,
            ..test_defaults()
        };
        let clock = ManualClock::new();
        let scorer = CohortClockScorer {
            clock: clock.clone(),
            // A screen of five creatures prices a full-corpus creature at
            // 1.5s, so a cohort needs 3s beyond the apply reserve.
            cohort_delay: Duration::from_millis(10),
            ordinary_delay,
            ordinary: false,
            cohort_mode,
        };
        let run = establish_run_with_clock(&cfg, &scorer, &clock).unwrap();
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        let launched = journal.contains(r#""record":"full""#);
        if !launched {
            assert_eq!(run.stop_reason, "budget", "{journal}");
        }
        launched
    }

    /// Issue #310: the ordinary confirmation of a cohort-mode win is a scorer
    /// call of its own, so a run that can pay for a cohort but not for the
    /// cohort plus its confirmation starts none, and one that can pay for both
    /// does. Deleting `cost.confirms` or the confirmation's reserve fails it.
    #[test]
    fn a_cohort_mode_run_starts_no_cohort_it_cannot_also_confirm() {
        // Cheap confirmation: 0.1s opening baseline, ample budget for both.
        assert!(cohort_clock_run_launches_a_cohort(
            Duration::from_millis(100),
            true
        ));
        // Costly confirmation: the 8s opening baseline prices it at 16s, more
        // than the 20s budget leaves once it has been scored.
        assert!(!cohort_clock_run_launches_a_cohort(
            Duration::from_secs(8),
            true
        ));
        // Control: the same costs with no cohort mode have no confirmation to
        // pay for, and the same budget launches the cohort.
        assert!(cohort_clock_run_launches_a_cohort(
            Duration::from_secs(8),
            false
        ));
    }

    #[test]
    fn a_generous_budget_leaves_the_cohort_untrimmed() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(600),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: 4,
            ..test_defaults()
        };
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        establish_run(&cfg, &scorer).unwrap();
        let journal = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        assert!(journal.contains(r#""record":"budget""#), "{journal}");
        let report =
            crate::report::summarise(&[&cfg.output_dir.join("experiments.jsonl")]).unwrap();
        assert_eq!(report.budget_trims, 0, "the guard must be inert here");
        assert_eq!(report.budget_dropped, 0);
    }

    #[test]
    fn the_trim_line_names_what_was_dropped_and_why() {
        let mut full = outcome_with(&[("h_a", 1.0)], None);
        full.dropped_individuals = 24;
        full.dropped_bundles = 7;
        assert_eq!(
            budget_trim_line(Duration::from_secs(240), 18_000.0, &full),
            "full: budget 240s, est 18s/creature → 1 of 32 entries; dropped 31 (24 individual, 7 bundle)"
        );
    }

    #[test]
    fn omitted_learnings_dir_writes_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = config(tmp.path());
        let _ = establish_run(&cfg, &ScriptedScorer::ok(0.9, 0.1)).unwrap();
        assert!(!tmp.path().join("learnings").exists());
        assert!(
            !cfg.output_dir.join("learnings").exists(),
            "loop must not invent a learnings dir"
        );
    }

    // ---------------------------------------------------------------------
    // Issue #77: per-run screening progress — restart, never spin, and report.
    // ---------------------------------------------------------------------

    /// Every journal record of `kind`, in the order they were written.
    ///
    /// A line that does not parse fails the test rather than being skipped: a
    /// serialisation this change broke must never look like a missing record.
    fn journal_records(out: &std::path::Path, kind: &str) -> Vec<serde_json::Value> {
        let text = std::fs::read_to_string(out.join("experiments.jsonl")).unwrap();
        text.lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).expect("journal line is JSON"))
            .filter(|v| v["record"] == kind)
            .collect()
    }

    /// A scorer that prefers the incumbent to every candidate, so a run screens
    /// batch after batch without ever accepting and restarting on a win.
    fn losing_scorer() -> ScriptedScorer {
        ScriptedScorer {
            baseline_score: 0.80,
            candidate_score: Some(0.10),
            ..ScriptedScorer::ok(0.80, 0.20)
        }
    }

    /// Config that exhausts its sweep every batch: two neurons, two candidates.
    fn restart_cfg(
        creature: std::path::PathBuf,
        train: std::path::PathBuf,
        out: std::path::PathBuf,
        learnings_dir: Option<std::path::PathBuf>,
        max_experiments: Option<u64>,
    ) -> OckhamConfig {
        OckhamConfig {
            creature,
            training_data: train,
            output_dir: out,
            timeout: Duration::from_secs(30),
            max_experiments,
            seed: Some(1),
            candidates: 2,
            learnings_dir,
            learnings_host: Some("t".into()),
            ..test_defaults()
        }
    }

    /// Issue #110: the pre-pass runs before coverage and the learnings store,
    /// so both must describe the canonicalised creature — never a neuron the
    /// exact rewrite already removed.
    #[test]
    fn coverage_and_learnings_describe_the_canonicalised_creature() {
        let tmp = tempfile::tempdir().unwrap();
        let creature = tmp.path().join("creature.json");
        let c = crate::fixtures::creature(
            1,
            1,
            vec![
                // Core folds a relay only behind a listed IDENTITY source.
                crate::fixtures::neuron("hidden", "h_src", 0.0, Some("IDENTITY")),
                // Collapsible: an IDENTITY passthrough the pre-pass removes.
                crate::fixtures::neuron("hidden", "h_pass", 0.0, Some("IDENTITY")),
                // Not collapsible: only the scorer may decide about this one.
                crate::fixtures::neuron("hidden", "h_live", 0.1, Some("TANH")),
                crate::fixtures::neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                crate::fixtures::synapse("input-0", "h_src", 1.0),
                crate::fixtures::synapse("input-0", "h_live", 0.5),
                crate::fixtures::synapse("h_src", "h_pass", 1.0),
                crate::fixtures::synapse("h_src", "output-0", 0.3),
                crate::fixtures::synapse("h_pass", "h_live", 1.0),
                crate::fixtures::synapse("h_live", "output-0", 0.7),
            ],
        );
        std::fs::write(&creature, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let train = tmp.path().join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![1.0f32], vec![1.0f32]), (vec![2.0], vec![2.0])],
        )
        .unwrap();
        let learnings_dir = tmp.path().join("learnings");
        let cfg = OckhamConfig {
            exact_cleanup: true,
            // One batch wide enough for every visit the pre-pass leaves: the
            // two surviving neurons and their five edges, all of them
            // candidates the shared engine builds (#182).
            candidates: 7,
            ..restart_cfg(
                creature,
                train.clone(),
                tmp.path().join("out"),
                Some(learnings_dir.clone()),
                Some(1),
            )
        };
        let run = establish_run(&cfg, &losing_scorer()).unwrap();

        let report = run.exact_cleanup.expect("the pre-pass reports");
        assert!(report.changed);
        assert!(
            report.removed_neurons.iter().any(|n| n.uuid == "h_pass"),
            "{:?}",
            report.removed_neurons
        );

        // Coverage counts what is left to screen, not what was proven away.
        let cov = coverage_json(&cfg.output_dir);
        assert_eq!(cov.hidden, 2, "{cov:?}");
        assert_eq!(
            cov.checked, 7,
            "the surviving neurons and their edges: {cov:?}"
        );

        // Screen records name the surviving structure only: a verdict about a
        // neuron the creature no longer has would poison the fleet cache.
        let uuids = screened_uuids(&screens_store(&learnings_dir, &train));
        assert_eq!(
            uuids
                .iter()
                .filter(|v| crate::sweep::parse_synapse_key(v).is_none())
                .collect::<Vec<&String>>(),
            vec!["h_live", "h_src"],
            "{uuids:?}"
        );
        assert!(
            !uuids.iter().any(|v| v.contains("h_pass")),
            "the pre-pass removed h_pass, so no visit may name it: {uuids:?}"
        );
    }

    /// What #77 removes: before this an exhausted sweep ended the run outright,
    /// so a creature the fleet had already worked through stopped being
    /// screened. Asserted on the batch records, never on wall-clock — a timing
    /// assertion would pass on a fast machine and prove nothing either way.
    #[test]
    fn an_exhausted_sweep_restarts_rather_than_issuing_empty_batches() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = restart_cfg(
            creature,
            train,
            tmp.path().join("out"),
            Some(tmp.path().join("learnings")),
            Some(4),
        );
        let run = establish_run(&cfg, &losing_scorer()).unwrap();

        assert_eq!(run.stop_reason, "max-experiments");
        let batches = journal_records(&cfg.output_dir, "batch");
        assert_eq!(batches.len(), 4, "{batches:?}");
        for batch in &batches {
            // A full batch, or a short one only because the pass ran out of
            // visits — which is exactly when the sweep restarts. A short batch
            // with visits still remaining would be the idle spin #77 removed.
            // The short one may be all skips: a tail of edge visits the razor
            // refuses is work, not idling (#138).
            let candidates = batch["candidates"].as_u64().unwrap();
            let reached = candidates + batch["skipped"].as_u64().unwrap();
            assert!(
                reached > 0,
                "an exhausted sweep must refill, not issue an empty batch: {batch}"
            );
            assert!(
                candidates == 2 || batch["remaining"] == 0,
                "a short batch is only ever the end of a pass: {batch}"
            );
        }
        let restarts = journal_records(&cfg.output_dir, "sweepRestart");
        assert_eq!(
            restarts.len(),
            1,
            "one restart per exhausted pass, and four batches of two over six \
             visits complete exactly one: {restarts:?}"
        );
        assert_eq!(restarts[0]["restarts"], 1);
        assert_eq!(restarts[0]["hidden"], 2);
        assert_eq!(restarts[0]["newly_screened"], 6, "{restarts:?}");
    }

    /// Issue #140, the acceptance case: a run that exhausts its sweep, restarts
    /// it and screens on into the next pass must say so in the artefacts. The
    /// unique percentage stops at 100% by design — the pass counters are what
    /// tell an operator the razor is on pass 4, not stuck at the end of pass 1.
    #[test]
    fn the_artefacts_report_the_completed_sweeps_and_the_pass_in_progress() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        // Three complete passes over a six-visit creature — two hidden neurons
        // and the four edges between them (#138) — at two candidates a batch.
        let cfg = restart_cfg(
            creature,
            train.clone(),
            tmp.path().join("out"),
            Some(tmp.path().join("learnings")),
            Some(10),
        );
        establish_run(&cfg, &losing_scorer()).unwrap();

        let restarts = journal_records(&cfg.output_dir, "sweepRestart");
        assert_eq!(restarts.len(), 3, "{restarts:?}");
        let report = coverage_report_json(&cfg.output_dir);
        let passes = report
            .passes
            .expect("the artefact carries the pass counters");
        assert_eq!(
            passes.sweep_restarts_run, 3,
            "every restart is a complete sweep: {passes:?}"
        );
        assert_eq!(passes.sweeps_completed_epoch, 3);
        assert_eq!(passes.current_pass, 4, "the fourth pass is under way");
        assert!(
            passes.visited_run >= 2,
            "the run visited both neurons repeatedly: {passes:?}"
        );
        assert_eq!(
            report.coverage.checked, report.coverage.checkable,
            "the unique visit sweep finished — neurons and edges alike: {:?}",
            report.coverage
        );
        assert!(
            report.coverage.sweep_complete(),
            "the whole visit population is checked, which is exactly why the pass \
             counters — not the percentage — say the razor is still working: {:?}",
            report.coverage
        );

        let text =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert!(
            text.contains(
                "passes:    3 strict complete this epoch · 3 strict this run · pass 4 in progress"
            ),
            "{text}"
        );
        assert!(
            text.contains("rescan:    3.33 creature-equivalent this run · 20 visit attempts"),
            "{text}"
        );
        assert!(
            text.contains("visits:    neurons 8 (0 revisits) · synapses 12 (0 revisits)"),
            "{text}"
        );

        // `report` reads the same counters out of the journal, so the two
        // GRQ-facing surfaces cannot disagree about which pass this was.
        let summary =
            crate::report::summarise(&[cfg.output_dir.join("experiments.jsonl")]).unwrap();
        assert_eq!(summary.passes, Some(passes));
        assert_eq!(
            summary.sweep_restarts, passes.sweep_restarts_run,
            "the restart count and the pass counters are the same event"
        );

        // The markers outlive the run: a second run over the same corpus opens
        // on pass 4 rather than starting the count again.
        let store = screens_store(&tmp.path().join("learnings"), &train);
        let markers = store.load_passes().unwrap();
        assert_eq!(markers.len(), 3, "{markers:?}");
        assert_eq!(
            crate::learnings::epoch_passes(&markers, store.corpus_identity()),
            3
        );

        let second = OckhamConfig {
            output_dir: tmp.path().join("out-2"),
            ..cfg.clone()
        };
        establish_run(&second, &losing_scorer()).unwrap();
        let next = coverage_report_json(&second.output_dir)
            .passes
            .expect("the second run carries them too");
        assert_eq!(
            next.sweeps_completed_epoch, 6,
            "the epoch total is the fleet's, not one run's: {next:?}"
        );
        assert_eq!(next.sweep_restarts_run, 3, "{next:?}");
        assert_eq!(next.current_pass, 7);
        assert_eq!(
            coverage_report_json(&second.output_dir).newly_screened,
            0,
            "the second run added no unique coverage — only passes"
        );
        assert!(
            next.revisited_run > 0,
            "re-screening a finished creature is revisiting: {next:?}"
        );
    }

    /// The epoch total is the **fleet's**: several hosts sweep the same creature
    /// at once, so the count is read back from the store at the end of the run
    /// rather than counted forward from what it held at the start. Counting
    /// forward would report this host's passes plus a snapshot, and would also
    /// claim a marker a store fault had dropped.
    #[test]
    fn the_epoch_pass_total_counts_every_host_that_swept_this_corpus() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");

        // Another host got here first and completed two passes of its own.
        let other =
            LearningsStore::new(&learnings_dir, corpus_identity(&train), "GRQ-other".into());
        for pass in 1..=2 {
            other.append_pass(&other.pass_marker(pass, 2)).unwrap();
        }
        // A pass over a different corpus is a different epoch, and counts here
        // for nothing.
        let foreign = LearningsStore::new(
            &learnings_dir,
            "some-other-corpus".into(),
            "GRQ-other".into(),
        );
        foreign.append_pass(&foreign.pass_marker(1, 2)).unwrap();

        // Ten batches of two over a six-visit creature: three complete passes.
        let cfg = restart_cfg(
            creature,
            train,
            tmp.path().join("out"),
            Some(learnings_dir),
            Some(10),
        );
        establish_run(&cfg, &losing_scorer()).unwrap();

        let passes = coverage_report_json(&cfg.output_dir)
            .passes
            .expect("the artefact carries the pass counters");
        assert_eq!(passes.sweep_restarts_run, 3, "{passes:?}");
        assert_eq!(
            passes.sweeps_completed_epoch, 5,
            "two from the other host plus three from this run: {passes:?}"
        );
        assert_eq!(passes.current_pass, 6);
    }

    /// A marker the store could not accept is **not** reported as though it had
    /// landed: the epoch total is what the fleet can read back, so a run cannot
    /// publish a pass count the next run will not find. The run itself is
    /// unharmed — a reporting cache fault must never cost pruning — and its own
    /// restarts are still reported.
    #[test]
    fn a_pass_marker_the_store_refused_is_not_counted_as_a_completed_pass() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        // A directory where this host's marker file belongs: every append fails.
        std::fs::create_dir_all(learnings_dir.join("passes").join("t.jsonl")).unwrap();

        // Ten batches of two over a six-visit creature: three complete passes.
        let cfg = restart_cfg(
            creature,
            train,
            tmp.path().join("out"),
            Some(learnings_dir),
            Some(10),
        );
        let run = establish_run(&cfg, &losing_scorer()).unwrap();
        assert_eq!(run.stop_reason, "max-experiments", "the run still finishes");

        let passes = coverage_report_json(&cfg.output_dir)
            .passes
            .expect("the artefact carries the pass counters");
        assert_eq!(
            passes.sweep_restarts_run, 3,
            "this run's own restarts are known whatever the store did: {passes:?}"
        );
        assert_eq!(
            passes.sweeps_completed_epoch, 0,
            "an unwritten marker is not a recorded pass: {passes:?}"
        );
        assert_eq!(passes.current_pass, 1);
    }

    /// The recycling half of the restart: with every neuron already screened,
    /// block A is empty and the fresh sweep is the stalest-first order itself.
    #[test]
    fn a_fully_screened_creature_refills_after_a_restart_stalest_first() {
        let creature = hidden_creature(&["h_a", "h_b", "h_c"]);
        let stats = stats_of(&creature);
        // Oldest screen first: h_c was looked at longest ago.
        let screens: Vec<Screened> = [("h_a", 30u64), ("h_b", 20), ("h_c", 10)]
            .into_iter()
            .map(|(uuid, unix_secs)| Screened {
                blocked_reason: Default::default(),
                version: crate::learnings::SCREENS_FORMAT_VERSION,
                scan_block_records: None,
                uuid: uuid.into(),
                kind: "identity".into(),
                outcome: ScreenOutcomeKind::Loser,
                unix_secs,
                host: "t".into(),
                corpus_identity: None,
            })
            .collect();

        let mut sweep = fresh_sweep(
            &creature,
            &stats,
            7,
            crate::ordering::OrderingConfig::default(),
            true,
            &screens,
            &PriorHint::none(),
            &HashMap::new(),
            &HashSet::new(),
        );
        // Only the neurons carry screen records here, so the never-checked edge
        // visits (#138) lead the walk and the neurons follow, stalest first —
        // which is the recycling this pins.
        let sweep_len = sweep.order.len();
        let neurons: Vec<&String> = sweep
            .order
            .iter()
            .filter(|v| crate::sweep::parse_synapse_key(v).is_none())
            .collect();
        assert_eq!(
            neurons,
            vec!["h_c", "h_b", "h_a"],
            "a restart on a fully screened creature recycles stalest-first"
        );
        let (batch, _) = sweep.fill_batch(&creature, &stats, sweep_len);
        assert_eq!(
            batch
                .iter()
                .map(|c| c.uuid.as_str())
                .filter(|u| crate::sweep::parse_synapse_key(u).is_none())
                .collect::<Vec<_>>(),
            vec!["h_c", "h_b", "h_a"],
            "the restart must still fill batches, in that order"
        );
    }

    /// The same recycling driven through the loop itself: a run over a
    /// creature the fleet has already screened end to end must keep filling
    /// batches across the restart, stalest neuron first each time.
    #[test]
    fn a_run_over_a_fully_screened_creature_recycles_stalest_first_across_a_restart() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        // h_b was looked at longest ago, so it is the stalest of the two. Every
        // visit the creature carries is seeded — the edges as well as the
        // neurons (#138) — because "already screened end to end" is what this
        // test is about, and the edges are freshest so the neurons still lead.
        // All are filed under the run's own corpus, so they are current-epoch
        // coverage rather than history (#100).
        let edges: Vec<(String, u64)> =
            crate::sweep::present_visits(&hidden_creature(&["h_a", "h_b"]))
                .into_iter()
                .filter(|v| crate::sweep::parse_synapse_key(v).is_some())
                .enumerate()
                .map(|(i, key)| (key, 300 + i as u64))
                .collect();
        for (uuid, unix_secs) in [("h_a".to_string(), 200u64), ("h_b".to_string(), 100)]
            .into_iter()
            .chain(edges)
        {
            store
                .append_screen(&Screened {
                    blocked_reason: Default::default(),
                    version: crate::learnings::SCREENS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: uuid.clone(),
                    kind: "identity".into(),
                    outcome: ScreenOutcomeKind::Loser,
                    unix_secs,
                    host: "seed".into(),
                    corpus_identity: Some(store.corpus_identity().to_string()),
                })
                .unwrap();
        }
        // Seven batches of one over a six-visit creature: the whole sweep, then
        // one more after the restart.
        let cfg = OckhamConfig {
            candidates: 1,
            ..restart_cfg(
                creature,
                train,
                tmp.path().join("out"),
                Some(learnings_dir),
                Some(7),
            )
        };
        let run = establish_run(&cfg, &losing_scorer()).unwrap();

        assert_eq!(run.stop_reason, "max-experiments");
        assert_eq!(
            run.newly_screened, 0,
            "re-screening an already-screened creature advances no coverage"
        );
        // One record per batch, and the last comes after the restart.
        let filed: Vec<String> = store
            .load_screens()
            .unwrap()
            .into_iter()
            .filter(|s| s.host == "t")
            .map(|s| s.uuid)
            .collect();
        assert_eq!(
            filed[..2],
            ["h_b".to_string(), "h_a".to_string()],
            "the stalest two must be screened first"
        );
        // More records than the creature has proposable visits, so the sweep
        // was walked through and recycled. The exact count is not asserted:
        // screen records are timestamped in whole seconds, so once the run has
        // re-filed one the staleness order among them is genuinely a tie.
        assert!(
            filed.len() > 4,
            "the restart must refill rather than starve the run: {filed:?}"
        );
        // The third batch recycles one of the two again. Which one is not
        // asserted: both carry a record from this same second, and screen
        // records are timestamped in whole seconds, so their staleness is
        // genuinely equal by then.
        assert_eq!(journal_records(&cfg.output_dir, "sweepRestart").len(), 1);
    }

    /// A restart that would re-exhaust immediately must stop with a reason.
    /// Every neuron here is a fresh known failure, so no pass can ever propose.
    #[test]
    fn a_creature_that_can_never_propose_stops_instead_of_looping() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        let now = crate::incumbent::now_unix();
        // Every visit is a fresh known failure — the two neurons and all four
        // edges. Since Issue #182 the edges out of `input-0` are candidates
        // the shared engine builds, so they need a verdict too: nothing on
        // this creature is refused structurally any more.
        let out_a = crate::sweep::synapse_key("h_a", "output-0");
        let out_b = crate::sweep::synapse_key("h_b", "output-0");
        let in_a = crate::sweep::synapse_key("input-0", "h_a");
        let in_b = crate::sweep::synapse_key("input-0", "h_b");
        seed_verdicts(
            &store,
            &[
                ("h_a", Outcome::Rejected, Some(-1.0), now),
                ("h_b", Outcome::Rejected, Some(-1.0), now),
                (out_a.as_str(), Outcome::Rejected, Some(-1.0), now),
                (out_b.as_str(), Outcome::Rejected, Some(-1.0), now),
                (in_a.as_str(), Outcome::Rejected, Some(-1.0), now),
                (in_b.as_str(), Outcome::Rejected, Some(-1.0), now),
            ],
        );
        let cfg = restart_cfg(
            creature,
            train,
            tmp.path().join("out"),
            Some(learnings_dir),
            None,
        );
        let run = establish_run(&cfg, &losing_scorer()).unwrap();

        assert_eq!(run.stop_reason, "no-candidates");
        // Was 0 before Issue #93: a visit a standing verdict suppressed filed
        // nothing, so a barren pass reported no coverage at all. The pass still
        // stops — nothing could be proposed — but the two visits it made are
        // coverage, and pretending otherwise is what pinned `checked`.
        assert_eq!(run.newly_screened, 6);
        assert!(
            journal_records(&cfg.output_dir, "sweepRestart").is_empty(),
            "a barren pass must stop, not restart into the same nothing"
        );
    }

    /// Issue #93: the kind filed against a skip is two buckets wide, so the
    /// reason is logged. Issue #103 counts it by reason **code**, so the log
    /// line, the screen record and the coverage breakdown all say the same
    /// thing — and a class can never be one-per-neuron again, because it no
    /// longer comes from the message text.
    #[test]
    fn skip_reasons_are_tallied_by_code_not_by_neuron() {
        use crate::blocked::BlockedReason;
        use crate::sweep::SweepSkip;
        let skip = |uuid: &str, reason: String, blocked: Option<BlockedReason>| SweepSkip {
            uuid: uuid.into(),
            permutation_index: 0,
            reason,
            blocked,
        };
        let rejected = |uuid: &str| {
            skip(
                uuid,
                format!("candidate for `{uuid}` failed creature.validate()"),
                Some(BlockedReason::ValidationFailed),
            )
        };
        let skips = vec![
            rejected("h_a"),
            rejected("h_b"),
            rejected("h_c"),
            skip(
                "h_d",
                "typed synapse `h_d`→`h_if` (condition); skipped".into(),
                Some(BlockedReason::Other),
            ),
            skip("h_e", crate::sweep::KNOWN_FAILURE_REASON.into(), None),
            skip(
                "h_f",
                "non-finite mean NaN".into(),
                Some(BlockedReason::MissingActivation),
            ),
        ];
        assert_eq!(
            skip_reason_tally(&skips),
            "validation-failed: 3, known-failure: 1, missing-activation: 1, other: 1",
            "commonest first, then alphabetical, and no uuid in sight"
        );
    }

    /// A standing full-corpus verdict is checked in the strongest sense — the
    /// cut was proposed, scored and judged — so it is never counted as blocked,
    /// whatever the message on it says.
    #[test]
    fn a_known_failure_files_no_blocked_reason() {
        use crate::blocked::BlockedReason;
        use crate::sweep::SweepSkip;
        let known = SweepSkip {
            uuid: "h_known".into(),
            permutation_index: 0,
            reason: crate::sweep::KNOWN_FAILURE_REASON.into(),
            blocked: None,
        };
        let blocked = SweepSkip {
            uuid: "h_blocked".into(),
            permutation_index: 1,
            reason: "candidate for `h_blocked` failed creature.validate()".into(),
            blocked: Some(BlockedReason::ValidationFailed),
        };
        let known = skip_try(&known);
        assert_eq!(known.kind, crate::learnings::SCREEN_KIND_KNOWN_FAILURE);
        assert_eq!(known.blocked_reason, None);
        let blocked = skip_try(&blocked);
        assert_eq!(blocked.kind, crate::learnings::SCREEN_KIND_SKIPPED);
        assert_eq!(
            blocked.blocked_reason,
            Some(BlockedReason::ValidationFailed),
            "a blocked visit files the code that stopped it"
        );

        // Fail closed: a skip carrying neither the known-failure reason nor a
        // code is blocked for an unknown reason, never upgraded to a verdict
        // the fleet never reached.
        let unexplained = SweepSkip {
            uuid: "h_odd".into(),
            permutation_index: 2,
            reason: "something new".into(),
            blocked: None,
        };
        let unexplained = skip_try(&unexplained);
        assert_eq!(unexplained.kind, crate::learnings::SCREEN_KIND_SKIPPED);
        assert_eq!(unexplained.blocked_reason, Some(BlockedReason::Other));
    }

    /// Issue #136: a synapse visit files exactly what a neuron visit files —
    /// the visit key in `uuid`, the same two kinds, the same reason — so an
    /// edge the razor can never cut is recorded as looked-at-and-blocked
    /// rather than sitting unchecked forever.
    #[test]
    fn a_synapse_visit_files_the_same_screen_record_a_neuron_visit_does() {
        use crate::blocked::BlockedReason;
        use crate::learnings::{ScreenOutcomeKind, file_screens};
        use crate::sweep::{SweepSkip, synapse_key};
        let key = synapse_key("h_a", "h_b");
        let blocked_skip = SweepSkip {
            uuid: key.clone(),
            permutation_index: 0,
            reason: "candidate for the edge failed creature.validate()".into(),
            blocked: Some(BlockedReason::ValidationFailed),
        };
        let blocked = skip_try(&blocked_skip);
        assert_eq!(blocked.uuid, key, "the key is what was visited");
        assert_eq!(blocked.kind, crate::learnings::SCREEN_KIND_SKIPPED);
        assert_eq!(
            blocked.blocked_reason,
            Some(BlockedReason::ValidationFailed)
        );
        assert_eq!(blocked.outcome, ScreenOutcomeKind::Loser);

        let known_skip = SweepSkip {
            uuid: key.clone(),
            permutation_index: 1,
            reason: crate::sweep::KNOWN_FAILURE_REASON.into(),
            blocked: None,
        };
        let known = skip_try(&known_skip);
        assert_eq!(known.uuid, key);
        assert_eq!(known.kind, crate::learnings::SCREEN_KIND_KNOWN_FAILURE);

        // And filed, the blocked record answers `blocked_category()` with the
        // reason the visit reported.
        let mut filed = Vec::new();
        file_screens(None, &[blocked, known], &mut filed, None);
        assert_eq!(
            filed[0].blocked_category(),
            Some(BlockedReason::ValidationFailed)
        );
        assert_eq!(filed[1].blocked_category(), None);
        assert!(filed.iter().all(|f| f.uuid == key));
    }

    /// Issue #77 point 3, the sizing rules, unit by unit. A measured screen is
    /// the best answer; a full-corpus estimate scaled by the sample rate is the
    /// fallback; screening disabled means the batch *is* a cohort.
    #[test]
    fn the_screening_reserve_is_sized_at_one_batch() {
        let mut cost = CostModel::new(Some(0.05), 1.0);
        assert_eq!(cost.screen_batch_ms(99), None, "nothing measured yet");

        // The opening baseline: one creature over the full corpus, 200ms.
        cost.observe_baseline(200);
        assert_eq!(
            cost.screen_batch_ms(99),
            Some(200.0 * 0.05 * 100.0),
            "a screen scores the same creatures over 5% of the corpus"
        );
        // A measured screen beats every estimate of one.
        cost.observe_screen(1_000, 100);
        assert_eq!(cost.screen_batch_ms(99), Some(10.0 * 100.0));

        let mut off = CostModel::new(None, 1.0);
        off.observe_baseline(200);
        assert_eq!(
            off.screen_batch_ms(9),
            Some(200.0 * 10.0),
            "with screening disabled the check is the full cohort itself"
        );
    }

    /// Issue #104: a ladder batch runs every rung, so the reserve must price
    /// every rung — not just the promotion stage it is measured in.
    #[test]
    fn the_reserve_prices_every_rung_of_a_ladder() {
        let ladder = crate::screening::ScreenLadder::parse("0.0025,0.01,0.05", 0.01).unwrap();
        let multiple = batch_cost_multiple(&ladder);
        assert!(
            (multiple - (0.0025 + 0.01 + 0.05) / 0.05).abs() < 1e-12,
            "multiple={multiple}"
        );
        assert_eq!(
            batch_cost_multiple(&crate::screening::ScreenLadder::single(0.05).unwrap()),
            1.0,
            "the control is exactly one pass"
        );

        let control = {
            let mut c = CostModel::new(Some(0.05), 1.0);
            c.observe_baseline(200);
            c.screen_batch_ms(99).unwrap()
        };
        let laddered = {
            let mut c = CostModel::new(Some(0.05), multiple);
            c.observe_baseline(200);
            c.screen_batch_ms(99).unwrap()
        };
        assert!(
            (laddered - control * multiple).abs() < 1e-9,
            "control={control} laddered={laddered}"
        );
    }

    /// The reserve is claimed only when the budget is down to one batch, and
    /// never when one batch would swallow half the run.
    #[test]
    fn the_reserve_stands_only_when_the_budget_is_down_to_one_batch() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = OckhamConfig {
            timeout: Duration::from_secs(10),
            candidates: 99,
            ..config(tmp.path())
        };
        let mut cost = CostModel::new(Some(0.05), 1.0);
        assert!(
            !reserve_stands(&cost, &cfg, Duration::from_millis(10), 0),
            "an unmeasured reserve must never cost replay a cohort"
        );

        cost.observe_screen(1_000, 100); // 10ms/creature → 1s a batch
        assert!(!reserve_stands(&cost, &cfg, Duration::from_secs(4), 0));
        assert!(reserve_stands(&cost, &cfg, Duration::from_millis(999), 0));
        assert!(reserve_stands(&cost, &cfg, Duration::ZERO, 0));
        assert!(
            !reserve_stands(&cost, &cfg, Duration::ZERO, 1),
            "a run that has already screened has nothing left to guarantee"
        );

        // A batch costing more than half the run is the whole plan, not a
        // reserve: the run keeps its pre-#77 behaviour.
        let tiny = OckhamConfig {
            timeout: Duration::from_secs(1),
            ..cfg
        };
        assert!(!reserve_stands(&cost, &tiny, Duration::from_millis(500), 0));
    }

    /// The behaviour those rules buy, end to end: a run whose budget has fallen
    /// to its last batch stands the replay stage down and screens instead.
    ///
    /// Driven by an injected [`ManualClock`] rather than the wall clock (Issue
    /// #214). The budget is spent only where the run really spends it — in the
    /// scorer — because the scripted scorer advances that same clock by its
    /// per-creature delay instead of sleeping. Nothing here races a real
    /// deadline, so the decision under test is reached identically on a loaded
    /// CI runner, a shared laptop and ARM — and it spends no real time
    /// sleeping. The assertions are on what was screened and on record order,
    /// never on elapsed time.
    #[test]
    fn a_run_down_to_its_last_batch_screens_it_rather_than_replaying() {
        let tmp = tempfile::tempdir().unwrap();
        let uuids: Vec<String> = (0..12).map(|i| format!("h{i:02}")).collect();
        let names: Vec<&str> = uuids.iter().map(String::as_str).collect();
        let (creature, train) = hidden_paths(tmp.path(), &names);
        let learnings_dir = tmp.path().join("learnings");
        // Ten known wins: more replay work than one round of probing resolves,
        // so before #77 the replay stage spent every millisecond of what was
        // left and the run screened nothing at all.
        known_wins(&learnings_dir, &train, &names[..10]);
        let cfg = OckhamConfig {
            // The replay stage scores 15 creatures before it would come round
            // again (a combined-plan cohort, then a probe cohort, at 100ms a
            // creature). What is left of the budget is then below the 0.6s one
            // screening batch is estimated to cost, so the reserve stands and
            // the stage never gets its next round.
            timeout: Duration::from_millis(2_000),
            candidates: 11,
            screen_sample_rate: Some(0.5),
            ..restart_cfg(
                creature,
                train,
                tmp.path().join("out"),
                Some(learnings_dir),
                None,
            )
        };
        let clock = ManualClock::new();
        let opened = clock.now();
        let scorer = ScriptedScorer {
            delay_per_creature: Duration::from_millis(100),
            clock: Some(clock.clone()),
            ..losing_scorer()
        };
        let run = establish_run_with_clock(&cfg, &scorer, &clock).unwrap();

        assert!(
            clock.since(opened) >= Duration::from_millis(1_500),
            "the run must have spent its budget on the injected clock rather than              the wall clock: {:?}",
            clock.since(opened)
        );
        assert!(
            run.newly_screened > 0,
            "the reserve must buy this run a screening batch: {}",
            run.newly_screened
        );
        assert_eq!(
            coverage_json(&cfg.output_dir).checked,
            run.newly_screened,
            "every uuid the reserved batch screened must be counted as checked"
        );
        // The proof that the reserve, not luck, let the sweep in: the batch is
        // journalled after the replay stage's own cohorts.
        let text = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        let full = text
            .rfind(r#""record":"full""#)
            .expect("replay scored a cohort");
        let batch = text
            .find(r#""record":"batch""#)
            .expect("a batch was filled");
        assert!(
            batch > full,
            "the batch must follow the replay stage: {text}"
        );
    }

    /// A zero-progress run must be self-reporting: the count is in the stop
    /// record, in the run summary and in the coverage description block.
    #[test]
    fn the_stop_record_and_run_summary_carry_the_uuids_newly_screened() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d"]);
        let cfg = restart_cfg(
            creature,
            train,
            tmp.path().join("out"),
            Some(tmp.path().join("learnings")),
            Some(1),
        );
        let run = establish_run(&cfg, &losing_scorer()).unwrap();

        assert_eq!(
            run.newly_screened, 2,
            "one batch of two candidates, and no visit walked past: every edge the
             batch offered is a candidate the shared engine builds (#182)"
        );
        let stops = journal_records(&cfg.output_dir, "stop");
        assert_eq!(stops.len(), 1);
        assert_eq!(stops[0]["newly_screened"], 2, "{:?}", stops[0]);
        let text =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert!(
            text.contains("progress:  2 newly checked this run"),
            "{text}"
        );
    }

    /// A run that stops before screening anything reports zero progress rather
    /// than the same well-formed block a full batch renders.
    #[test]
    fn a_run_that_screened_nothing_reports_zero_progress() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = restart_cfg(
            creature,
            train,
            tmp.path().join("out"),
            Some(tmp.path().join("learnings")),
            Some(0),
        );
        let run = establish_run(&cfg, &losing_scorer()).unwrap();

        assert_eq!(run.stop_reason, "max-experiments");
        assert_eq!(run.newly_screened, 0);
        let cov = coverage_json(&cfg.output_dir);
        assert_eq!(
            cov.unchecked(),
            6,
            "the figures the warning names: 2 hidden neurons and 4 synapse visits"
        );
        let text =
            std::fs::read_to_string(cfg.output_dir.join(crate::coverage::COVERAGE_TEXT_FILE))
                .unwrap();
        assert!(
            text.contains("progress:  0 newly checked this run"),
            "{text}"
        );
    }

    /// The contract of #63, asserted end to end: every run advances the checked
    /// count by the batch size, bounded by the unchecked remainder.
    #[test]
    fn two_successive_runs_advance_the_checked_count_by_the_batch_size() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c"]);
        let learnings_dir = tmp.path().join("learnings");

        let first = restart_cfg(
            creature.clone(),
            train.clone(),
            tmp.path().join("out-1"),
            Some(learnings_dir.clone()),
            Some(1),
        );
        let first_run = establish_run(&first, &losing_scorer()).unwrap();
        assert_eq!(
            first_run.newly_screened, 2,
            "a full batch, and no visit walked past: every edge the batch \
             offered is a candidate the shared engine builds (#182)"
        );
        assert_eq!(coverage_json(&first.output_dir).checked, 2);

        let second = restart_cfg(
            creature,
            train,
            tmp.path().join("out-2"),
            Some(learnings_dir),
            Some(1),
        );
        let second_run = establish_run(&second, &losing_scorer()).unwrap();
        assert_eq!(
            second_run.newly_screened, 2,
            "bounded by the unchecked remainder, not the batch size"
        );
        let cov = coverage_json(&second.output_dir);
        assert_eq!(cov.checked, 4);
        assert_eq!(
            cov.unchecked(),
            5,
            "the four visits neither run reached: {cov:?}"
        );
    }

    // ---------------------------------------------------------------------
    // Issue #104: progressive adaptive screening.
    // ---------------------------------------------------------------------

    fn ladder_cfg(
        creature: std::path::PathBuf,
        train: std::path::PathBuf,
        out: std::path::PathBuf,
        stages: Option<&str>,
    ) -> OckhamConfig {
        OckhamConfig {
            creature,
            training_data: train,
            output_dir: out,
            timeout: Duration::from_secs(30),
            max_experiments: Some(4),
            seed: Some(1),
            candidates: 2,
            screen_stages: stages.map(|s| crate::screening::ScreenLadder::parse(s, 0.01).unwrap()),
            ..test_defaults()
        }
    }

    /// The ladder may only change *when* a candidate is dropped, never what the
    /// full scorer accepts: same scorer, same seed, same outcome.
    #[test]
    fn a_progressive_ladder_accepts_exactly_what_the_fixed_rate_control_accepts() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let winning = || ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.80),
            ..ScriptedScorer::ok(0.50, 0.50)
        };

        let control = ladder_cfg(
            creature.clone(),
            train.clone(),
            tmp.path().join("control"),
            None,
        );
        let control_run = establish_run(&control, &winning()).unwrap();

        let ladder = ladder_cfg(
            creature,
            train,
            tmp.path().join("ladder"),
            Some("0.0025,0.01,0.05"),
        );
        let ladder_run = establish_run(&ladder, &winning()).unwrap();

        assert_eq!(control_run.accepts, ladder_run.accepts);
        assert_eq!(control_run.stop_reason, ladder_run.stop_reason);
        assert_eq!(control_run.cumulative_delta, ladder_run.cumulative_delta);
        assert_eq!(
            control_run.baseline.score, ladder_run.baseline.score,
            "the authoritative opening is untouched by how candidates are screened"
        );
        assert!(control_run.accepts > 0, "the fixture must accept something");
    }

    /// The whole claim of #104: an obvious loser is paid for at the smallest
    /// sample and never reaches the larger ones.
    #[test]
    fn an_obvious_loser_stops_at_the_first_rung_of_the_ladder() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = ladder_cfg(
            creature,
            train,
            tmp.path().join("out"),
            Some("0.0025,0.01,0.05"),
        );
        let run = establish_run(&cfg, &losing_scorer()).unwrap();
        assert_eq!(run.stop_reason, "max-experiments");

        let stages = journal_records(&cfg.output_dir, "screenStage");
        assert!(!stages.is_empty(), "a progressive run journals its rungs");
        for stage in &stages {
            assert_eq!(
                stage["stage"], 0,
                "a candidate 70 points behind must never be re-tested at a larger sample: {stage}"
            );
            assert_eq!(stage["rate"], 0.0025);
            assert_eq!(stage["promoted"], 0);
            assert_eq!(stage["rejected"], stage["entered"]);
            assert_eq!(stage["outcome"], "carried");
        }
        // The batch still counts as screened: coverage is unaffected by which
        // rung ended the candidate.
        assert_eq!(run.newly_screened, 6);
    }

    /// The control's journal must not grow a record per batch it cannot use.
    #[test]
    fn the_fixed_rate_control_journals_no_stage_records() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = ladder_cfg(creature, train, tmp.path().join("out"), None);
        establish_run(&cfg, &losing_scorer()).unwrap();
        assert!(journal_records(&cfg.output_dir, "screenStage").is_empty());
        assert!(!journal_records(&cfg.output_dir, "screen").is_empty());
    }

    /// A borderline candidate climbs the ladder instead of dying at the bottom.
    #[test]
    fn a_borderline_candidate_is_carried_to_the_larger_samples() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = two_hidden_paths(tmp.path());
        let cfg = ladder_cfg(
            creature,
            train,
            tmp.path().join("out"),
            Some("0.0025,0.01,0.05"),
        );
        // A thousandth behind the incumbent — well inside the 0.01 margin.
        let scorer = ScriptedScorer {
            baseline_score: 0.80,
            candidate_score: Some(0.799),
            ..ScriptedScorer::ok(0.80, 0.20)
        };
        establish_run(&cfg, &scorer).unwrap();
        let stages = journal_records(&cfg.output_dir, "screenStage");
        let reached: Vec<i64> = stages.iter().filter_map(|s| s["stage"].as_i64()).collect();
        assert!(
            reached.contains(&2),
            "an uncertain candidate must collect more evidence: {stages:?}"
        );
        let promotion = stages
            .iter()
            .find(|s| s["stage"] == 2)
            .expect("promotion stage");
        assert_eq!(promotion["outcome"], "promoted");
        assert_eq!(
            promotion["promoted"], 0,
            "it still loses to `--screen-threshold`, which the ladder never relaxes"
        );
    }

    // ---------------------------------------------------------------------
    // Issue #202 — the pruning-fixture gate.
    //
    // The parent milestone's guarantee is that every hidden neuron and every
    // synapse of a fixture is a candidate the razor proposes. Turned into a
    // gate: a sweep over any pruning fixture files **no** blocked visit under
    // any live reason, and every record it does file names a candidate kind.
    // A non-zero count here is a regression — in Ockham, or in the sibling
    // NEAT-AI-core it builds against at head.
    // ---------------------------------------------------------------------

    /// Whether the fixture sweep is handed activation statistics at all.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Measurement {
        /// The corpus is scanned, exactly as a production run scans it.
        Measured,
        /// The run reads a cached measurement with no neuron and no input
        /// entries — the unmeasured shape Issue #199 prunes uncompensated.
        Unmeasured,
    }

    /// What one fixture sweep filed: its coverage and every screen record.
    struct FixtureSweep {
        coverage: Coverage,
        screens: Vec<crate::learnings::Screened>,
        /// Every activation-statistics cache the run left in its workspace.
        caches: Vec<ActivationStats>,
    }

    impl FixtureSweep {
        /// The Issue #202 gate: nothing blocked, under any reason, and every
        /// record a positive confirmation rather than an absent one.
        fn assert_nothing_blocked(&self, fixture: &str) {
            assert_eq!(
                self.coverage.blocked_by_reason,
                crate::blocked::BlockedBreakdown::default(),
                "{fixture}: every live reason must count zero, got {:?}",
                self.coverage.blocked_by_reason
            );
            assert_eq!(
                self.coverage.blocked_by_reason.total(),
                0,
                "{fixture}: {:?}",
                self.coverage.blocked_by_reason
            );
            assert_eq!(
                self.coverage.blocked, 0,
                "{fixture}: the blocked total must agree with the breakdown"
            );
            assert!(
                !self.screens.is_empty(),
                "{fixture}: a sweep that filed nothing proves nothing"
            );
            let kinds: Vec<&'static str> = crate::sweep::CandidateKind::ALL
                .into_iter()
                .map(crate::learnings::kind_label)
                .collect();
            for screen in &self.screens {
                assert_eq!(
                    screen.blocked_reason, None,
                    "{fixture}: {} carries a blocked reason",
                    screen.uuid
                );
                assert_eq!(
                    screen.blocked_category(),
                    None,
                    "{fixture}: {} reads back as blocked",
                    screen.uuid
                );
                assert!(
                    kinds.contains(&screen.kind.as_str()),
                    "{fixture}: {} filed kind {:?}, which is no candidate kind",
                    screen.uuid,
                    screen.kind
                );
            }
            assert_eq!(
                self.coverage.checked, self.coverage.checkable,
                "{fixture}: the batch must be wide enough for every visit"
            );
        }

        /// The run really swept with no statistics at all.
        ///
        /// Asserted rather than assumed: a seeded cache the run failed to read
        /// would not block it measuring — it would scan the corpus and store
        /// the result under its own key, leaving a second cache file and
        /// populated statistics behind. Without this, a drifting cache key
        /// would turn the unmeasured gate into a silent duplicate of the
        /// measured one, still green.
        fn assert_swept_unmeasured(&self, fixture: &str) {
            assert_eq!(
                self.caches.len(),
                1,
                "{fixture}: the run must read the seeded cache, not measure beside it"
            );
            let stats = &self.caches[0];
            assert!(
                stats.neurons.is_empty() && stats.inputs.is_empty(),
                "{fixture}: the run measured after all — {} neurons, {} inputs",
                stats.neurons.len(),
                stats.inputs.len()
            );
        }

        /// Visit keys that name a hidden neuron, not an edge.
        fn neuron_visits(&self) -> Vec<&str> {
            self.screens
                .iter()
                .map(|s| s.uuid.as_str())
                .filter(|v| crate::sweep::parse_synapse_key(v).is_none())
                .collect()
        }

        /// The `(from, to)` pair of every edge visit.
        fn edge_visits(&self) -> Vec<(&str, &str)> {
            self.screens
                .iter()
                .filter_map(|s| crate::sweep::parse_synapse_key(&s.uuid))
                .collect()
        }
    }

    /// Hand the run a cached measurement with no neuron and no input entries.
    ///
    /// Keyed exactly as [`crate::stats::ensure_activation_stats`] keys its
    /// cache, so the run loads it instead of scanning the corpus. This is the
    /// unmeasured run Issue #199 requires: no fold value resolves for any
    /// neuron or any input, so every candidate goes to core with no statistic
    /// at all and comes back approximate rather than blocked.
    fn seed_unmeasured_stats(cfg: &OckhamConfig, corpus: &crate::corpus::CorpusInfo) {
        let incumbent = Incumbent::load(&cfg.creature).unwrap();
        let sample = cfg.stats_sample_spec();
        let mut stats = ActivationStats::empty();
        stats.creature_checksum = incumbent.checksum.clone();
        stats.corpus_identity = corpus.identity.clone();
        stats.sample = sample;
        let path = crate::stats::cache_path(
            &cfg.output_dir.join("workspace"),
            &incumbent.checksum,
            &corpus.identity,
            &sample,
        );
        crate::stats::store_cached_stats(&path, &stats).unwrap();
    }

    /// Every activation-statistics cache file the run left in the workspace.
    ///
    /// The positive marker the unmeasured gate needs. A seeded cache the run
    /// did **not** read would not stop it scanning the corpus — it would store
    /// what it measured under its own key, so a second file would appear here.
    /// One file, still carrying no neurons and no inputs, is what says the run
    /// really swept with no statistics rather than quietly measuring after all.
    fn activation_caches(output_dir: &std::path::Path) -> Vec<ActivationStats> {
        let mut found: Vec<(std::ffi::OsString, ActivationStats)> =
            std::fs::read_dir(output_dir.join("workspace"))
                .expect("the run writes a workspace")
                .map(|e| e.unwrap())
                .filter(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with("activation-stats.")
                })
                .map(|e| {
                    let text = std::fs::read_to_string(e.path()).unwrap();
                    (
                        e.file_name(),
                        serde_json::from_str(&text)
                            .unwrap_or_else(|err| panic!("{}: {err}", e.path().display())),
                    )
                })
                .collect();
        found.sort_by(|a, b| a.0.cmp(&b.0));
        found.into_iter().map(|(_, stats)| stats).collect()
    }

    /// Sweep `fixture` end to end with a batch wide enough for every visit.
    ///
    /// The scorer is flat, so nothing is accepted and the creature under the
    /// sweep never changes: one batch reaches every hidden neuron and every
    /// edge the fixture carries, which is what makes the blocked count below a
    /// statement about the whole fixture rather than about a sample of it.
    fn sweep_fixture(
        tmp: &std::path::Path,
        fixture: &CreatureExport,
        measurement: Measurement,
    ) -> FixtureSweep {
        let path = tmp.join("creature.json");
        std::fs::write(&path, neat_core::creature_to_json_pretty(fixture).unwrap()).unwrap();
        let train = tmp.join("train");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[
                (vec![1.0f32; fixture.input], vec![1.0f32; fixture.output]),
                (vec![2.0f32; fixture.input], vec![2.0f32; fixture.output]),
            ],
        )
        .unwrap();

        // Every hidden neuron plus every distinct ordered pair: the width the
        // gate needs, computed from the fixture rather than hard-coded, so a
        // fixture that grows a neuron cannot quietly stop being swept whole.
        let hidden = fixture
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "hidden")
            .count();
        let pairs: std::collections::HashSet<(&str, &str)> = fixture
            .synapses
            .iter()
            .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()))
            .collect();
        let learnings_dir = tmp.join("learnings");
        let cfg = OckhamConfig {
            creature: path,
            training_data: train.clone(),
            output_dir: tmp.join("out"),
            timeout: Duration::from_secs(60),
            max_experiments: Some(1),
            seed: Some(1),
            candidates: hidden + pairs.len(),
            learnings_dir: Some(learnings_dir.clone()),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        let corpus = crate::corpus::corpus_info(
            &train,
            &TrainingDataConfig::new(fixture.input, fixture.output),
        )
        .unwrap();
        if measurement == Measurement::Unmeasured {
            seed_unmeasured_stats(&cfg, &corpus);
        }
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        FixtureSweep {
            coverage: coverage_json(&cfg.output_dir),
            screens: LearningsStore::new(&learnings_dir, corpus.identity, "t".into())
                .load_screens()
                .unwrap(),
            caches: activation_caches(&cfg.output_dir),
        }
    }

    /// The aggregate fixture of Issue #202: an `IF` output over a `MINIMUM`
    /// hidden neuron, so the aggregate paths are actually walked.
    #[test]
    fn the_if_minimum_fixture_visits_the_aggregate_paths_and_blocks_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let fixture = crate::fixtures::if_minimum_creature();
        let aggregates: std::collections::HashSet<&str> =
            crate::fixtures::aggregate_uuids(&fixture)
                .into_iter()
                .collect();
        assert!(
            aggregates.contains("h_min") && aggregates.contains("output-0"),
            "the fixture must carry a hidden aggregate and an aggregate output: {aggregates:?}"
        );

        let swept = sweep_fixture(tmp.path(), &fixture, Measurement::Measured);
        swept.assert_nothing_blocked("if_minimum_creature");

        let aggregate_neurons: Vec<&str> = swept
            .neuron_visits()
            .into_iter()
            .filter(|v| aggregates.contains(v))
            .collect();
        assert!(
            !aggregate_neurons.is_empty(),
            "the sweep must visit at least one aggregate neuron, visited {:?}",
            swept.neuron_visits()
        );
        let into_aggregate: Vec<(&str, &str)> = swept
            .edge_visits()
            .into_iter()
            .filter(|(_, to)| aggregates.contains(to))
            .collect();
        assert!(
            !into_aggregate.is_empty(),
            "the sweep must visit at least one edge into an aggregate, visited {:?}",
            swept.edge_visits()
        );
    }

    /// The same fixture swept with **no** statistics at all.
    ///
    /// The unmeasured half of the gate (Issue #199): a caller measurement with
    /// no neuron and no input entries must still prune every visit
    /// uncompensated through core, never file `missing-activation`.
    #[test]
    fn an_unmeasured_sweep_of_the_if_minimum_fixture_blocks_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let swept = sweep_fixture(
            tmp.path(),
            &crate::fixtures::if_minimum_creature(),
            Measurement::Unmeasured,
        );
        swept.assert_swept_unmeasured("if_minimum_creature (unmeasured)");
        swept.assert_nothing_blocked("if_minimum_creature (unmeasured)");
    }

    /// The forest-heavy shape of Issue #93: a `MAXIMUM` aggregate, the neuron
    /// feeding it, and one ordinary neuron beside them.
    #[test]
    fn the_aggregate_blocked_paths_fixture_blocks_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let swept = sweep_fixture(
            tmp.path(),
            &aggregate_blocked_creature(),
            Measurement::Measured,
        );
        swept.assert_nothing_blocked("aggregate_blocked_paths");
    }

    /// `creature` with every edge into the output moved into the band that
    /// already lost (Issue #308), so none is ranked: the sweep tests count
    /// whole batches, and a ranked edge is a batch of its own.
    fn without_ranked_edges(mut creature: CreatureExport) -> CreatureExport {
        for s in &mut creature.synapses {
            if s.to_uuid == "output-0" {
                s.weight = crate::ordering::RANKED_EDGE_LOST_BAND.0;
            }
        }
        creature
    }

    /// `wide_creature` with an aggregate squash on every hidden neuron.
    #[test]
    fn the_wide_fixture_with_an_aggregate_squash_blocks_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let swept = sweep_fixture(
            tmp.path(),
            &without_ranked_edges(crate::fixtures::wide_creature(2, 3, "MAXIMUM")),
            Measurement::Measured,
        );
        swept.assert_nothing_blocked("wide_creature (MAXIMUM)");
    }

    /// `wide_creature` point-wise: the same topology, no aggregate anywhere.
    #[test]
    fn the_wide_fixture_point_wise_blocks_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let swept = sweep_fixture(
            tmp.path(),
            &without_ranked_edges(crate::fixtures::wide_creature(2, 3, "TANH")),
            Measurement::Measured,
        );
        swept.assert_nothing_blocked("wide_creature (TANH)");
    }

    /// One hidden IDENTITY neuron: the exact-collapse rung.
    #[test]
    fn the_hidden_identity_fixture_blocks_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let swept = sweep_fixture(
            tmp.path(),
            &crate::fixtures::hidden_identity_creature(0.25, 0.5),
            Measurement::Measured,
        );
        swept.assert_nothing_blocked("hidden_identity_creature");
    }

    /// The pure-synapse-win shape of Issue #138.
    #[test]
    fn the_shortcut_edge_fixture_blocks_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let swept = sweep_fixture(
            tmp.path(),
            &crate::fixtures::shortcut_edge_creature(),
            Measurement::Measured,
        );
        swept.assert_nothing_blocked("shortcut_edge_creature");
    }

    /// The smallest fixture there is: no hidden neuron, edges out of an
    /// observation only.
    #[test]
    fn the_identity_fixture_blocks_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let swept = sweep_fixture(
            tmp.path(),
            &crate::fixtures::identity_creature(2, 2),
            Measurement::Measured,
        );
        swept.assert_nothing_blocked("identity_creature");
    }

    // ---- Issue #316: one corpus, one exploration order ---------------------

    /// A second training corpus whose records differ from `hidden_paths`'.
    fn other_corpus(tmp: &std::path::Path) -> std::path::PathBuf {
        let train = tmp.join("train-other");
        std::fs::create_dir(&train).unwrap();
        write_bin_file(
            &train.join("0.bin"),
            &[(vec![5.0f32], vec![5.0f32]), (vec![6.0], vec![6.0])],
        )
        .unwrap();
        train
    }

    /// `(seed, permutation_identity)` the journal's start record names.
    fn start_order(out: &std::path::Path) -> (u64, String) {
        let start = journal_records(out, "start");
        assert_eq!(start.len(), 1, "{start:?}");
        (
            start[0]["seed"].as_u64().expect("start seed"),
            start[0]["permutation_identity"]
                .as_str()
                .expect("start permutation identity")
                .to_string(),
        )
    }

    fn order_cfg(
        creature: &std::path::Path,
        train: &std::path::Path,
        out: std::path::PathBuf,
        seed: Option<u64>,
    ) -> OckhamConfig {
        OckhamConfig {
            creature: creature.to_path_buf(),
            training_data: train.to_path_buf(),
            output_dir: out,
            timeout: Duration::from_secs(30),
            max_experiments: Some(1),
            seed,
            candidates: 2,
            ..test_defaults()
        }
    }

    fn corpus_identity_of(train: &std::path::Path) -> String {
        crate::corpus::corpus_info(train, &TrainingDataConfig::new(1, 1))
            .unwrap()
            .identity
    }

    #[test]
    fn independent_runs_over_one_corpus_walk_the_same_order() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d", "h_e"]);
        let a = order_cfg(&creature, &train, tmp.path().join("out-a"), None);
        let b = order_cfg(&creature, &train, tmp.path().join("out-b"), None);
        establish_run(&a, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        establish_run(&b, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        let (seed_a, identity_a) = start_order(&a.output_dir);
        let (seed_b, identity_b) = start_order(&b.output_dir);
        assert_eq!(seed_a, seed_b, "no per-run random seed");
        assert_eq!(identity_a, identity_b);
        assert_eq!(
            seed_a,
            crate::ordering::exploration_seed(&corpus_identity_of(&train)),
            "the default seed is the corpus-derived one"
        );
    }

    #[test]
    fn a_changed_corpus_scrambles_the_order() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d", "h_e"]);
        let other = other_corpus(tmp.path());
        let a = order_cfg(&creature, &train, tmp.path().join("out-a"), None);
        let b = order_cfg(&creature, &other, tmp.path().join("out-b"), None);
        establish_run(&a, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        establish_run(&b, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        let (seed_a, identity_a) = start_order(&a.output_dir);
        let (seed_b, identity_b) = start_order(&b.output_dir);
        assert_ne!(seed_a, seed_b);
        assert_ne!(identity_a, identity_b);
    }

    #[test]
    fn an_explicit_seed_replays_a_recorded_order() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c", "h_d", "h_e"]);
        let derived = order_cfg(&creature, &train, tmp.path().join("out-a"), None);
        let recorded = establish_run(&derived, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        let (seed_a, identity_a) = start_order(&derived.output_dir);
        assert_eq!(recorded.seed, seed_a);

        let replay = order_cfg(&creature, &train, tmp.path().join("out-b"), Some(seed_a));
        establish_run(&replay, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_eq!(start_order(&replay.output_dir), (seed_a, identity_a));

        let one = order_cfg(&creature, &train, tmp.path().join("out-c"), Some(42));
        let two = order_cfg(&creature, &train, tmp.path().join("out-d"), Some(42));
        establish_run(&one, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        establish_run(&two, &ScriptedScorer::ok(0.50, 0.50)).unwrap();
        assert_eq!(start_order(&one.output_dir), start_order(&two.output_dir));
        assert_eq!(start_order(&one.output_dir).0, 42, "--seed still overrides");
    }

    #[test]
    fn old_epoch_coverage_neither_suppresses_nor_counts_as_current() {
        let tmp = tempfile::tempdir().unwrap();
        let uuids = ["h_a", "h_b", "h_c", "h_d"];
        let (creature, train) = hidden_paths(tmp.path(), &uuids);
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        for visit in crate::sweep::present_visits(&hidden_creature(&uuids)) {
            store
                .append_screen(&Screened {
                    blocked_reason: Default::default(),
                    version: crate::learnings::SCREENS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: visit,
                    kind: "identity".into(),
                    outcome: ScreenOutcomeKind::Loser,
                    unix_secs: 10,
                    host: "t".into(),
                    corpus_identity: Some("an-older-corpus".into()),
                })
                .unwrap();
        }
        let cfg = OckhamConfig {
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            ..order_cfg(&creature, &train, tmp.path().join("out"), None)
        };
        let run = establish_run(&cfg, &losing_scorer()).unwrap();
        assert_eq!(run.accepts, 0);
        assert!(
            run.newly_screened > 0,
            "old-epoch coverage must not suppress a visit: {}",
            run.newly_screened
        );
        let filed: Vec<Screened> = store
            .load_screens()
            .unwrap()
            .into_iter()
            .filter(|s| s.unix_secs > 10)
            .collect();
        assert!(!filed.is_empty());
        assert!(
            filed
                .iter()
                .all(|s| s.corpus_identity.as_deref() == Some(store.corpus_identity())),
            "the run files current-epoch records: {filed:?}"
        );
    }

    #[test]
    fn corrupt_screen_history_is_nonfatal_and_keeps_the_corpus_order() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = hidden_paths(tmp.path(), &["h_a", "h_b", "h_c"]);
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        std::fs::create_dir_all(store.screens_dir()).unwrap();
        std::fs::write(store.screens_host_path(), "{this is not json\n").unwrap();
        let cfg = OckhamConfig {
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            ..order_cfg(&creature, &train, tmp.path().join("out"), None)
        };
        establish_run(&cfg, &ScriptedScorer::ok(0.50, 0.50))
            .expect("unreadable screen history must never stop the run");
        assert_eq!(
            start_order(&cfg.output_dir).0,
            crate::ordering::exploration_seed(&corpus_identity_of(&train)),
            "with no readable history the order is the corpus-seeded one"
        );
    }

    /// Issue #309: an unranked bare deletion is scored on its own, so replay
    /// keeps it out of the plain wins that `replay_plans` combines.
    #[test]
    fn replay_keeps_a_bare_deletion_out_of_the_combined_plain_wins() {
        let bare = crate::sweep::bare_deletion_key("a", "b");
        let ranked_bare = crate::sweep::bare_deletion_key("c", "d");
        let ranked = crate::sweep::synapse_key("e", "f");
        let plain_edge = crate::sweep::synapse_key("g", "h");
        let applied: Vec<String> = [
            "h_a".to_string(),
            bare.clone(),
            plain_edge.clone(),
            ranked_bare.clone(),
            ranked.clone(),
        ]
        .to_vec();
        let products: HashMap<String, f64> =
            [(ranked_bare.clone(), 0.5), (ranked.clone(), 0.4)].into();
        let (r, b, p) = split_replay_wins(&applied, &products);
        assert_eq!(r, vec![ranked_bare, ranked], "a ranked key stays ranked");
        assert_eq!(b, vec![bare], "an unranked bare key is its own bucket");
        assert_eq!(p, vec!["h_a".to_string(), plain_edge]);
        for plan in replay_plans(&p) {
            assert!(plan.iter().all(|u| !crate::sweep::is_bare_deletion_key(u)));
        }
    }

    #[test]
    fn replay_yields_a_sweep_batch_between_ranked_edge_passes() {
        let tmp = tempfile::tempdir().unwrap();
        let (creature, train) = ranked_fan_paths(tmp.path());
        let learnings_dir = tmp.path().join("learnings");
        let store = screens_store(&learnings_dir, &train);
        for (i, from) in ["h1", "h2", "h3"].into_iter().enumerate() {
            store
                .append(&crate::learnings::Learning {
                    version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: crate::sweep::synapse_key(from, "d"),
                    kind: "synapse".into(),
                    outcome: Outcome::Accepted,
                    unix_secs: 10 + i as u64,
                    host: "t".into(),
                    full_delta: Some(1e-8),
                    group: None,
                })
                .unwrap();
        }
        let cfg = OckhamConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            timeout: Duration::from_secs(30),
            max_experiments: Some(8),
            seed: Some(1),
            candidates: 2,
            learnings_dir: Some(learnings_dir),
            learnings_host: Some("t".into()),
            ..test_defaults()
        };
        establish_run(&cfg, &losing_scorer()).unwrap();
        let text = std::fs::read_to_string(cfg.output_dir.join("experiments.jsonl")).unwrap();
        let kinds: Vec<String> = text
            .lines()
            .map(|l| {
                serde_json::from_str::<serde_json::Value>(l).unwrap()["record"]
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .filter(|k| k == "batch" || k == "full")
            .collect();
        let second_full = kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| *k == "full")
            .nth(1)
            .map(|(i, _)| i)
            .expect("at least two replay passes ran");
        assert!(
            kinds[..second_full].iter().any(|k| k == "batch"),
            "a sweep batch must run between replay passes: {kinds:?}"
        );
    }

    /// Issue #316: a dense ranked-edge prefix and a short budget, with no
    /// learnings cache and unchecked-first off. Before the exploration slots
    /// the ranked edges held every synapse slot of the head, so no unranked
    /// edge was reachable; now a corpus seed reaches some of them.
    #[test]
    fn a_short_budget_reaches_past_a_ranked_prefix_without_unchecked_first_or_a_cache() {
        use crate::fixtures::{creature, neuron, synapse};
        let mut neurons = Vec::new();
        let mut synapses = Vec::new();
        for i in 0..20 {
            let id = format!("s{i:02}");
            neurons.push(neuron("hidden", &id, 0.0, Some("TANH")));
            synapses.push(synapse("input-0", &id, 1.0));
            synapses.push(synapse(&id, "dest", 0.5));
        }
        neurons.push(neuron("hidden", "dest", 0.0, Some("TANH")));
        synapses.push(synapse("dest", "output-0", 1.0));
        for i in 0..8 {
            let id = format!("u{i:02}");
            neurons.push(neuron("hidden", &id, 0.0, Some("TANH")));
            synapses.push(synapse("input-0", &id, 1.0));
            // Inside the band that already lost, so unranked.
            synapses.push(synapse(&id, "output-0", 2e-6));
        }
        neurons.push(neuron("output", "output-0", 0.0, Some("IDENTITY")));
        let creature = creature(1, 1, neurons, synapses);
        let mut stats = stats_of(&creature);
        for (i, n) in stats.neurons.iter_mut().enumerate() {
            n.min = -(i as f64 + 1.0);
            n.max = i as f64 + 1.0;
        }
        let (ranked, rest) = crate::ordering::synapse_order_parts(&creature, &stats, 0);
        assert!(ranked.len() >= 20 && !rest.is_empty());
        const BUDGET: usize = 8;
        let unranked_in_head = |order: &[String]| {
            order
                .iter()
                .take(BUDGET)
                .filter(|v| rest.contains(*v))
                .count()
        };
        let mut reached = 0;
        for seed in 0..16u64 {
            // A ranking strategy keeps the ranked edges ahead of the unranked
            // ones in the synapse half, which is the prefix the issue means.
            let cfg = crate::ordering::OrderingConfig {
                strategy: crate::ordering::Ordering::LowVariance,
                ..crate::ordering::OrderingConfig::default()
            };
            let raw = Sweep::with_ordering(&creature, &stats, seed, cfg);
            assert_eq!(
                unranked_in_head(&raw.order),
                0,
                "seed {seed}: before the exploration slots the head is all prefix"
            );
            let fresh = fresh_sweep(
                &creature,
                &stats,
                seed,
                cfg,
                false,
                &[],
                &PriorHint::none(),
                &HashMap::new(),
                &HashSet::new(),
            );
            let mut sorted = fresh.order.clone();
            sorted.sort();
            let mut expected = raw.order.clone();
            expected.sort();
            assert_eq!(sorted, expected, "seed {seed}: a permutation");
            reached += unranked_in_head(&fresh.order);
        }
        assert!(
            reached > 0,
            "the exploration slots must reach unranked edges within {BUDGET} visits"
        );
    }

    /// Issue #316: the walk over a run of short epochs. Each epoch is a new
    /// corpus (a new seed) and a fresh sweep over the same creature with a
    /// small visit budget, as the fleet runs it.
    #[test]
    fn repeated_short_epochs_advance_both_visit_kinds_and_beat_no_history() {
        use crate::fixtures::{creature, neuron, synapse};
        // Twenty sources feed one smooth destination `dest` (fan 20, weight
        // 0.5): every edge into it ranks (#308). Eight more neurons sit on
        // fan-1 paths whose edges stay unranked.
        let mut neurons = Vec::new();
        let mut synapses = Vec::new();
        for i in 0..20 {
            let id = format!("s{i:02}");
            neurons.push(neuron("hidden", &id, 0.0, Some("TANH")));
            synapses.push(synapse("input-0", &id, 1.0));
            synapses.push(synapse(&id, "dest", 0.5));
        }
        neurons.push(neuron("hidden", "dest", 0.0, Some("TANH")));
        synapses.push(synapse("dest", "output-0", 1.0));
        for i in 0..8 {
            let id = format!("u{i:02}");
            neurons.push(neuron("hidden", &id, 0.0, Some("TANH")));
            synapses.push(synapse("input-0", &id, 1.0));
            // Inside the band that already lost, so unranked.
            synapses.push(synapse(&id, "output-0", 2e-6));
        }
        neurons.push(neuron("output", "output-0", 0.0, Some("IDENTITY")));
        let creature = creature(1, 1, neurons, synapses);
        let mut stats = stats_of(&creature);
        for (i, n) in stats.neurons.iter_mut().enumerate() {
            n.min = -(i as f64 + 1.0);
            n.max = i as f64 + 1.0;
        }
        let edges = crate::ordering::RankedEdges::new(&creature, &stats);
        let is_ranked = |visit: &str| {
            crate::sweep::parse_synapse_key(visit)
                .is_some_and(|(from, to)| edges.product(from, to).is_some())
        };
        let hidden = |visit: &str| crate::sweep::parse_synapse_key(visit).is_none();

        let wins = ["s03", "s11", "u02"];
        let prior_records: Vec<HistoricalLearning> = wins
            .iter()
            .map(|uuid| HistoricalLearning {
                corpus_identity: "corpus-old".into(),
                learning: crate::learnings::Learning {
                    version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: (*uuid).into(),
                    kind: "ablation".into(),
                    outcome: Outcome::Accepted,
                    unix_secs: 5,
                    host: "t".into(),
                    full_delta: Some(0.1),
                    group: None,
                },
            })
            .collect();

        const EPOCHS: u64 = 6;
        const BUDGET: usize = 8;
        let walk = |remember: bool| -> (Vec<usize>, HashSet<String>) {
            let mut last_seen: HashMap<String, u64> = HashMap::new();
            let mut union: HashSet<String> = HashSet::new();
            let mut growth = Vec::new();
            for e in 0..EPOCHS {
                let identity = format!("corpus-{e}");
                let seed = crate::ordering::exploration_seed(&identity);
                let prior = PriorHint {
                    enabled: true,
                    records: &prior_records,
                    corpus_identity: &identity,
                    min_improvement: 1e-6,
                };
                let sweep = fresh_sweep(
                    &creature,
                    &stats,
                    seed,
                    crate::ordering::OrderingConfig::default(),
                    true,
                    &[],
                    &prior,
                    &last_seen,
                    &HashSet::new(),
                );
                assert_eq!(sweep.old_corpus_first, wins.len());
                let before = union.len();
                for visit in sweep.order.iter().take(BUDGET) {
                    last_seen.insert(visit.clone(), e + 1);
                    union.insert(visit.clone());
                }
                growth.push(union.len() - before);
                if !remember {
                    last_seen.clear();
                }
            }
            (growth, union)
        };
        let (growth, with_history) = walk(true);
        let (_, without_history) = walk(false);

        let kinds = |set: &HashSet<String>| {
            let ranked = set.iter().filter(|v| is_ranked(v)).count();
            let unranked = set.iter().filter(|v| !hidden(v) && !is_ranked(v)).count();
            let neurons = set.iter().filter(|v| hidden(v)).count();
            (neurons, ranked, unranked)
        };
        eprintln!(
            "epochs={EPOCHS} budget={BUDGET}: with history unique={} (neurons, ranked, unranked)={:?} growth={growth:?}; \
             without history unique={} (neurons, ranked, unranked)={:?}",
            with_history.len(),
            kinds(&with_history),
            without_history.len(),
            kinds(&without_history),
        );
        assert!(
            growth.iter().all(|g| *g > 0),
            "the union must grow every epoch: {growth:?}"
        );
        let (neurons, ranked, unranked) = kinds(&with_history);
        assert!(
            with_history
                .iter()
                .any(|v| hidden(v) && !wins.contains(&v.as_str())),
            "neurons beyond the prior wins are reached: {with_history:?}"
        );
        assert!(neurons > wins.len());
        assert!(ranked >= 1, "a ranked synapse is reached");
        assert!(unranked >= 1, "an unranked synapse is reached");
        assert!(
            with_history.len() > without_history.len(),
            "history must beat none: {} vs {}",
            with_history.len(),
            without_history.len()
        );
    }
}
