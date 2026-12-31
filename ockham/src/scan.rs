//! Exact full-corpus feasibility scan (Issue #321).
//!
//! One pass over the whole corpus produces a full-corpus predicted Δerror for
//! every eligible visit — every single-synapse cut and every hidden-neuron
//! ablation — and turns it into a predicted Δscore with the same score formula
//! the scorer applies ([`neat_core::score`]). The sampled screen and the
//! full-corpus scorer keep their authority unchanged: the scan only *proposes*
//! and *ranks*; the scorer alone accepts.
//!
//! # How it works
//!
//! 1. **Compile the incumbent** once through [`neat_core::compile_creature`]
//!    and read back the exact forward-pass layout: per-neuron squash, bias and
//!    synapse span, per-synapse source, weight and role, in the order the
//!    compiled forward pass walks them. Recomputing a neuron walks the same
//!    span in the same order, so every activation matches the scorer's own
//!    arithmetic to f32 rounding.
//! 2. **Cache the incumbent's activations** for one block of records: the
//!    compiled forward pass runs once per record and every neuron's activation
//!    is kept (one f32 per neuron per record, block-sized to the host).
//! 3. **Model each cut the way Ockham applies it** — the same rules
//!    [`crate::prune`]'s core engine implements. An edge removal folds
//!    `w·μ` into an ordinary target's bias and drops the term outright at an
//!    aggregate target; a constant substitution keeps the edge with the source
//!    replaced by its mean; an identity collapse changes no activation at all.
//!    The perturbation is then `w·(μ − x)` (fold) or `−w·x` (drop), per
//!    record, with the target recomputed exactly.
//! 4. **Propagate exactly, topologically, through only the neurons that
//!    changed.** Ordinary squashes recompute their weighted sum in compiled
//!    span order and apply the real [`neat_core::squash::apply_squash`]; an
//!    `IF` recomputes its condition and branch sums and re-selects the branch
//!    (`condition_sum > 0.0`, exactly as the forward pass does); `MINIMUM` /
//!    `MAXIMUM` recompute over their inputs. Each changed neuron is
//!    recomputed once, in index order, so a neuron fed by two changed
//!    predecessors is never counted twice. The cone stops as soon as a change
//!    is exactly `0.0`.
//! 5. **Score it.** The per-record error change accumulates in f64 and the
//!    predicted Δscore combines it with the cut's complexity change under
//!    [`neat_core::score`], using the growth cost inferred from the run's own
//!    authoritative baseline — the formula is never copied.
//!
//! Unsupported structure — a squash the propagator does not implement (the
//! retired `MEAN`, the deprecated `HYPOT` / `HYPOTv2` and any other aggregate;
//! `IF`, `MINIMUM` and `MAXIMUM` are implemented), a recurrent
//! (non-forward-only) creature, a cost function other than `MSE` / `RMSE` —
//! fails the scan with a clear error rather than substituting an estimate.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use neat_core::loss::mse_record;
use neat_core::range::apply_limit_range;
use neat_core::score::{
    ScoreComponents, complexity_penalty, compute_score_components, magnitude_penalty,
};
use neat_core::squash::{SquashType, apply_squash};
use neat_core::synapse_type::SynapseType;
use neat_core::{
    CreatureExport, NeuronExport, SynapseExport, TrainingDataConfig, compile_creature,
    parse_squash_name,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cancel::CancelToken;
use crate::clock::Clock;
use crate::collapse::{CollapseOptions, collapse_identity};
use crate::corpus::{CorpusInfo, for_each_chunk};
use crate::signature::MergeIndex;
use crate::stats::{ActivationStats, source_value};
use crate::sweep::{
    CandidateKind, edge_visits, is_bare_deletion_key, is_identity, parse_synapse_key, propose,
};

/// Records held in one activation-cache block (Issue #321).
///
/// A block of this many records × the production creature's 10,610 neurons ×
/// 4 bytes is about 350 MB; halve it on a small host.
pub const DEFAULT_SCAN_BLOCK_RECORDS: usize = 8_192;

/// Scan-cache format version, bumped when the prediction schema or the
/// propagator's arithmetic changes. Version 2: the exact propagator and the
/// core complexity model change every prediction, so v1 caches are never read.
/// Version 3: cascading cuts are no longer predicted, and `baseline_error` is
/// finalised under the cost, so v2 caches carry figures v3 must not supply.
/// Version 4: a cut that strands only a source is predicted with core's own
/// post-cut components, so v3 caches route it as unmodeled. Version 5: a cut
/// that strands a hidden target is predicted the same way (core folds the
/// target at the value the propagator gives it), so v4 caches route it as
/// unmodeled.
pub const SCAN_FORMAT_VERSION: u32 = 5;

/// The screen-cache kind every scanned visit files (Issue #321).
///
/// A distinct state so an `estimated` record is never read as a scored one,
/// while still counting the visit as checked for coverage.
pub const SCREEN_KIND_ESTIMATED: &str = "estimated";

/// Absolute gap between a predicted Δ and the scorer's Δ above which a
/// calibration warning is reported. Predicted and scored Δ should agree to f32
/// accumulation noise, well under 1e-7 (Issue #321), so a gap beyond 1e-7 is
/// warned about as a bug to fix, never tolerated.
pub const CALIBRATION_WARN_GAP: f64 = 1e-7;

/// Why a scan could not run at all.
#[derive(Debug, Clone, PartialEq)]
pub enum ScanError {
    /// The creature carries a squash the propagator does not implement
    /// exactly (`MEAN`, retired by NEAT-AI-core #975, or another aggregate
    /// outside `IF` / `MINIMUM` / `MAXIMUM`).
    UnsupportedSquash {
        /// The neuron carrying the unsupported squash.
        uuid: String,
        /// The squash name as declared.
        squash: String,
    },
    /// An edge reads a neuron listed at or after its target, so the
    /// declaration order is not topological and sparse propagation would read
    /// a source the cone has not recomputed yet.
    RecurrentEdge {
        /// The edge's source.
        from: String,
        /// The edge's target.
        to: String,
    },
    /// The scorer's cost function is not `MSE` or `RMSE`.
    UnsupportedCost(String),
    /// The scorer reported no cost function, so the scan cannot know whether
    /// its error is an `MSE` mean or an `RMSE`; it is never assumed.
    CostNotReported,
    /// A magnitude or squash complexity penalty core would charge could not be
    /// computed, so a cut's complexity change cannot be exact.
    Score(String),
    /// The incumbent cannot be compiled.
    Compile(String),
    /// The growth cost cannot be inferred from the authoritative baseline.
    GrowthCost(String),
    /// Corpus streaming failed.
    Corpus(String),
    /// The run was cancelled mid-scan.
    Cancelled,
    /// The run's deadline passed mid-scan.
    Deadline,
}

impl std::fmt::Display for ScanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScanError::UnsupportedSquash { uuid, squash } => write!(
                f,
                "neuron `{uuid}` uses squash `{squash}`, which the exact propagator does not \
                 implement; refuse rather than estimate (--scan=false to run without the scan)"
            ),
            ScanError::RecurrentEdge { from, to } => write!(
                f,
                "synapse `{from}`→`{to}` reads a source listed at or after its target, so the \
                 creature is not forward-only and the scan cannot propagate exactly"
            ),
            ScanError::UnsupportedCost(cost) => write!(
                f,
                "scorer cost `{cost}` is not supported by the exact scan (only MSE and RMSE \
                 are); refuse rather than estimate (--scan=false to run without the scan)"
            ),
            ScanError::CostNotReported => write!(
                f,
                "the scorer reported no cost function, so the exact scan cannot tell an MSE \
                 error from an RMSE one; refuse rather than assume (--scan=false to run without \
                 the scan)"
            ),
            ScanError::Score(m) => write!(f, "cannot compute a complexity penalty: {m}"),
            ScanError::Compile(m) => write!(f, "cannot compile the incumbent: {m}"),
            ScanError::GrowthCost(m) => write!(f, "cannot infer the scorer's growth cost: {m}"),
            ScanError::Corpus(m) => write!(f, "corpus scan failed: {m}"),
            ScanError::Cancelled => write!(f, "scan cancelled"),
            ScanError::Deadline => write!(f, "scan stopped at the run deadline"),
        }
    }
}

impl std::error::Error for ScanError {}

/// How the propagator models one visit's applied transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ScanModel {
    /// Edge(s) removed; ordinary targets take the `w·μ` bias fold, aggregate
    /// targets lose the term (the core prune).
    Prune,
    /// The neuron becomes a constant: every outgoing edge is kept and its
    /// source value replaced by the measured mean (constant substitution).
    Substitute,
    /// An exact identity collapse — every activation is unchanged, so the
    /// predicted Δerror is exactly `0.0`.
    IdentityCollapse,
    /// An edge from a source the creature fixes (`constant`, or a hidden
    /// neuron with nothing to sum) into an ordinary target: the fold is
    /// exact, so the predicted Δerror is f32 rounding noise around `0.0`.
    /// Reported separately so the run can see the free structural wins.
    FoldableConstant,
    /// The visit carries a correlated-merge proposal; the scan does not model
    /// the merge transform, so the visit stays on the ordinary sweep path.
    MergeEligible,
    /// The visit has no scannable cut (a non-hidden neuron, for example).
    Blocked,
}

/// One predicted cut (Issue #321).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Prediction {
    /// Visit key: a hidden-neuron UUID or a synapse visit key.
    pub uuid: String,
    /// `neuron` or `synapse`.
    pub visit: String,
    /// How the propagator modelled the applied transform.
    pub model: ScanModel,
    /// Predicted full-corpus Δerror (mean cost per record).
    pub delta_error: f64,
    /// Predicted full-corpus Δscore — `-Δerror - Δcomplexity`, under the
    /// scorer's own formula and this run's inferred growth cost.
    pub delta_score: f64,
    /// Structural Δ in scorer growth units (`hidden + synapses / 10`), negative
    /// when the cut removes structure. A cut that strands a source or a hidden
    /// target carries core's own post-cut counts.
    pub growth_units_delta: f64,
    /// Records on which the perturbation reached at least one output.
    pub records_touched: u64,
}

/// How well the scan's predictions back-tested against the learnings cache.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct BackTest {
    /// Previously full-scored single-synapse cuts replayed.
    pub rows: usize,
    /// Rows whose prediction exists on the current incumbent.
    pub matched: usize,
    /// Mean absolute gap between predicted Δscore and the recorded full Δ.
    pub mean_abs_gap: f64,
    /// Largest absolute gap.
    pub max_abs_gap: f64,
    /// AUC of the predicted Δ against the recorded accept/reject outcome.
    pub auc: f64,
}

/// The result of one feasibility scan over the incumbent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScanOutcome {
    /// Cache format version.
    pub format_version: u32,
    /// Incumbent checksum the scan was computed for.
    pub incumbent_checksum: String,
    /// Corpus identity the scan was computed over.
    pub corpus_identity: String,
    /// Tag of the activation-stats sample the fold values came from.
    pub stats_tag: String,
    /// Records the scan read.
    pub record_count: u64,
    /// Baseline error the scan's own forward pass measured, finalised under the
    /// cost the way the scorer reports it: the MSE mean for `MSE`,
    /// its square root for `RMSE`. Comparable with the scorer's baseline error.
    pub baseline_error: f64,
    /// Authoritative baseline error the scorer reported, for the gap check.
    pub scored_baseline_error: f64,
    /// Growth cost inferred from the authoritative baseline.
    pub growth_cost: f64,
    /// The scorer's cost name the predictions were computed under. A scan
    /// refuses a scorer that reports none ([`ScanError::CostNotReported`]), so
    /// only a pre-v5 cache can hold `None`, and it is never read. Predicted
    /// Δerror depends on it, so a cache must match it.
    #[serde(default)]
    pub cost_name: Option<String>,
    /// The authoritative baseline complexity penalty the growth cost was
    /// inferred from. Every predicted Δscore depends on it, so a cache must
    /// match it bit for bit.
    #[serde(default)]
    pub baseline_complexity_penalty: f64,
    /// Predictions, best (highest predicted Δscore) first.
    pub predictions: Vec<Prediction>,
    /// Visits the scan could not model; they stay on the sweep path.
    pub unmodeled: Vec<String>,
    /// The subset of [`Self::unmodeled`] routed there with the reason
    /// `cascade`: a cut that strands a source or a hidden target, whose core
    /// build is refused or does a rewrite the scan does not model (a fold of a
    /// neuron the cut does not strand, or an `IF` rewrite; see `core_after`),
    /// or is skipped because core's builds used their share of the run budget.
    /// A stranding cut core builds as modelled is predicted, not listed here.
    #[serde(default)]
    pub cascade_unmodeled: Vec<String>,
    /// Back-test against recorded single-synapse verdicts.
    pub back_test: BackTest,
    /// Wall time of the scan (ms).
    pub ms: u64,
}

impl ScanOutcome {
    /// Predicted Δscore for one visit, if the scan covered it.
    pub fn prediction(&self, uuid: &str) -> Option<&Prediction> {
        self.predictions.iter().find(|p| p.uuid == uuid)
    }

    /// The scan's own measured baseline error, finalised under the cost.
    pub fn baseline_error(&self) -> f64 {
        self.baseline_error
    }
}

/// How the run loop consumes a finished scan: the ranked queue of promising
/// visits and the growth cost the predictions are expressed in.
#[derive(Debug, Clone)]
pub struct ScanIndex {
    /// Predictions by visit key.
    by_uuid: HashMap<String, Prediction>,
    /// Visit keys in descending predicted-Δscore order.
    ranked: Vec<String>,
    /// Visits already handed to full scoring this incumbent.
    proposed: HashSet<String>,
    /// The scan's own measured baseline error.
    baseline_error: f64,
}

impl ScanIndex {
    /// Build the queue from a scan outcome.
    pub fn of(outcome: &ScanOutcome) -> Self {
        let by_uuid: HashMap<String, Prediction> = outcome
            .predictions
            .iter()
            .map(|p| (p.uuid.clone(), p.clone()))
            .collect();
        let mut ranked: Vec<String> = outcome.predictions.iter().map(|p| p.uuid.clone()).collect();
        ranked.sort_by(|a, b| {
            by_uuid[b]
                .delta_score
                .partial_cmp(&by_uuid[a].delta_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(b))
        });
        Self {
            by_uuid,
            ranked,
            proposed: HashSet::new(),
            baseline_error: outcome.baseline_error,
        }
    }

    /// The next promising visit not yet proposed and not in `avoid`.
    ///
    /// `None` when every remaining prediction is below `min_improvement` or
    /// already proposed.
    pub fn next_proposal(
        &mut self,
        min_improvement: f64,
        avoid: &HashSet<String>,
    ) -> Option<String> {
        self.ranked.iter().find_map(|u| {
            (!self.proposed.contains(u.as_str())
                && !avoid.contains(u)
                && self.by_uuid[u.as_str()].delta_score >= min_improvement)
                .then(|| u.clone())
        })
    }

    /// Mark a visit as handed to full scoring, whatever the cohort did with it.
    pub fn mark_proposed(&mut self, uuid: &str) {
        self.proposed.insert(uuid.to_string());
    }

    /// The prediction for one visit.
    pub fn prediction(&self, uuid: &str) -> Option<&Prediction> {
        self.by_uuid.get(uuid)
    }

    /// Visits still waiting to be proposed.
    pub fn remaining(&self, min_improvement: f64) -> usize {
        self.ranked
            .iter()
            .filter(|u| {
                !self.proposed.contains(u.as_str())
                    && self.by_uuid[u.as_str()].delta_score >= min_improvement
            })
            .count()
    }

    /// `true` when every scan-covered visit has been proposed.
    pub fn exhausted(&self, min_improvement: f64) -> bool {
        self.remaining(min_improvement) == 0
    }

    /// The scan's own measured baseline error.
    pub fn baseline_error(&self) -> f64 {
        self.baseline_error
    }
}

/// Scan-cache path keyed by format version, creature checksum, corpus identity
/// and the activation-stats sample the fold values came from.
pub fn cache_path(
    dir: &Path,
    checksum: &str,
    corpus_identity: &str,
    stats_tag: &str,
) -> std::path::PathBuf {
    dir.join(format!(
        "scan.v{SCAN_FORMAT_VERSION}.{checksum}.{corpus_identity}.{stats_tag}.json"
    ))
}

/// Load a scan cache file only when every key matches: the format version, the
/// creature checksum, the corpus, the stats sample, the scorer's cost name and
/// the baseline complexity penalty every prediction was computed under.
pub fn load_cached_scan(
    path: &Path,
    checksum: &str,
    corpus_identity: &str,
    stats_tag: &str,
    cost_name: Option<&str>,
    baseline_complexity_penalty: f64,
) -> Result<Option<ScanOutcome>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut outcome: ScanOutcome =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if outcome.format_version != SCAN_FORMAT_VERSION
        || outcome.incumbent_checksum != checksum
        || outcome.corpus_identity != corpus_identity
        || outcome.stats_tag != stats_tag
        || outcome.cost_name.as_deref() != cost_name
        || outcome.baseline_complexity_penalty.to_bits() != baseline_complexity_penalty.to_bits()
    {
        return Ok(None);
    }
    // The predictions a cached scan carries are reused for ranking and
    // calibration only; the wall-clock figure is this run's own.
    outcome.ms = 0;
    Ok(Some(outcome))
}

/// Write a scan outcome to `path`.
pub fn store_cached_scan(path: &Path, outcome: &ScanOutcome) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(outcome).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| format!("{}: {e}", path.display()))
}

/// One compiled synapse row, in the exact order [`compile_creature`] lays out.
#[derive(Debug, Clone, Copy)]
struct EdgeRow {
    /// Source neuron, absolute compiled index.
    from: u32,
    /// Destination neuron, absolute compiled index.
    to: u32,
    /// f32 weight the forward pass multiplies with.
    weight: f32,
    /// The creature's exact f64 weight: bias folds and magnitude penalties read
    /// this, as core does, never the rounded f32.
    weight64: f64,
    /// Role at the target.
    synapse_type: SynapseType,
}

/// The role a compiled row's type code names. Core's own codes are `0` to `3`;
/// any other code is refused by the caller rather than read as a default role.
fn synapse_type_of(code: u8) -> Option<SynapseType> {
    match code {
        0 => Some(SynapseType::Standard),
        1 => Some(SynapseType::Condition),
        2 => Some(SynapseType::Negative),
        3 => Some(SynapseType::Positive),
        _ => None,
    }
}

/// The compiled forward-pass layout, read back from [`neat_core::CompiledNetwork`].
#[derive(Debug)]
struct CompiledView {
    num_outputs: usize,
    /// Per absolute neuron index: squash, or `None` for inputs.
    squash: Vec<Option<SquashType>>,
    /// f32 bias, `0.0` for inputs.
    bias_f32: Vec<f32>,
    /// f64 bias from the export — the fold arithmetic happens on this.
    bias_f64: Vec<f64>,
    /// `true` for constant neurons.
    is_constant: Vec<bool>,
    /// `true` for input wires.
    is_input: Vec<bool>,
    /// `true` for output neurons.
    is_output: Vec<bool>,
    /// UUID per absolute index (`input-N` for inputs).
    uuid: Vec<String>,
    /// Compiled synapse span per absolute index.
    span_start: Vec<u32>,
    span_len: Vec<u16>,
    /// Every synapse row, compiled order.
    edges: Vec<EdgeRow>,
    /// Per absolute index: the compiled rows leaving this neuron.
    outgoing: Vec<Vec<u32>>,
    /// Visit pair `(from,to)` → the first compiled row for that pair.
    pair_row: HashMap<(String, String), u32>,
}

impl CompiledView {
    /// Build the view and refuse anything the propagator cannot handle.
    fn build(creature: &CreatureExport) -> Result<Self, ScanError> {
        let network = compile_creature(creature).map_err(|e| ScanError::Compile(e.to_string()))?;
        let num_inputs = network.num_inputs();
        let num_outputs = creature.output;
        let neurons = network.neurons();
        let synapses = network.synapses();
        let num_neurons = network.num_neurons();

        let mut squash = Vec::with_capacity(num_neurons);
        let mut bias_f32 = Vec::with_capacity(num_neurons);
        let mut bias_f64 = Vec::with_capacity(num_neurons);
        let mut is_constant = Vec::with_capacity(num_neurons);
        let mut is_input = Vec::with_capacity(num_neurons);
        let mut is_output = Vec::with_capacity(num_neurons);
        let mut uuid = Vec::with_capacity(num_neurons);
        let mut span_start = Vec::with_capacity(num_neurons);
        let mut span_len = Vec::with_capacity(num_neurons);

        for i in 0..num_inputs {
            squash.push(None);
            bias_f32.push(0.0);
            bias_f64.push(0.0);
            is_constant.push(false);
            is_input.push(true);
            is_output.push(false);
            uuid.push(format!("input-{i}"));
            span_start.push(0);
            span_len.push(0);
        }
        for (i, neuron) in creature.neurons.iter().enumerate() {
            let squash_type = parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY"))
                .map_err(|e| ScanError::Compile(e.to_string()))?;
            // The propagator implements the ordinary squashes and the
            // aggregates the creatures carry (IF, MINIMUM, MAXIMUM); every
            // other aggregate (MEAN, retired by NEAT-AI-core #975, the
            // deprecated HYPOT pair, or a future core addition) is refused,
            // never estimated.
            if squash_type.is_aggregate()
                && !matches!(
                    squash_type,
                    SquashType::Minimum | SquashType::Maximum | SquashType::If
                )
            {
                return Err(ScanError::UnsupportedSquash {
                    uuid: neuron.uuid.clone(),
                    squash: neuron.squash.clone().unwrap_or_else(|| "IDENTITY".into()),
                });
            }
            squash.push(Some(squash_type));
            bias_f32.push(neuron.bias as f32);
            bias_f64.push(neuron.bias);
            is_constant.push(neuron.neuron_type == "constant");
            is_input.push(false);
            is_output.push(neuron.neuron_type == "output");
            uuid.push(neuron.uuid.clone());
            let data = neurons[i];
            span_start.push(data.start_synapse);
            span_len.push(data.num_synapses);
        }

        // The compiled layout groups rows by target, in neuron declaration
        // order; recover the mapping row → absolute target index in one pass.
        let mut row_target = vec![0usize; synapses.len()];
        for (i, data) in neurons.iter().enumerate() {
            let start = data.start_synapse as usize;
            for target in row_target
                .iter_mut()
                .take(start + data.num_synapses as usize)
                .skip(start)
            {
                *target = num_inputs + i;
            }
        }

        // The compiler lays each target's rows out in creature order, targets in
        // declaration order. Pair every compiled row with its creature synapse so
        // folds and penalties read the exact f64 weight; the f32 row the forward
        // pass multiplies with is checked against it, and a mismatch refuses the
        // scan rather than guessing which weight a row carries.
        let mut by_target: HashMap<&str, Vec<&SynapseExport>> = HashMap::new();
        for synapse in &creature.synapses {
            by_target
                .entry(synapse.to_uuid.as_str())
                .or_default()
                .push(synapse);
        }
        let mut creature_rows: Vec<&SynapseExport> = Vec::with_capacity(synapses.len());
        for neuron in &creature.neurons {
            if let Some(rows) = by_target.get(neuron.uuid.as_str()) {
                creature_rows.extend(rows.iter().copied());
            }
        }

        let mut edges = Vec::with_capacity(synapses.len());
        let mut outgoing: Vec<Vec<u32>> = vec![Vec::new(); num_neurons];
        let mut pair_row: HashMap<(String, String), u32> = HashMap::new();
        for (k, row) in synapses.iter().enumerate() {
            let from = row.from_index as u32;
            let to = row_target[k] as u32;
            let key = (uuid[from as usize].clone(), uuid[to as usize].clone());
            let Some(source) = creature_rows.get(k).copied().filter(|s| {
                s.weight as f32 == row.weight
                    && s.from_uuid == uuid[from as usize]
                    && s.to_uuid == uuid[to as usize]
            }) else {
                return Err(ScanError::Compile(format!(
                    "compiled synapse row {k} does not follow the creature's synapse order"
                )));
            };
            let synapse_type = synapse_type_of(row.synapse_type).ok_or_else(|| {
                ScanError::Compile(format!(
                    "unknown synapse type {} on compiled row {k}",
                    row.synapse_type
                ))
            })?;
            edges.push(EdgeRow {
                from,
                to,
                weight: row.weight,
                weight64: source.weight,
                synapse_type,
            });
            outgoing[from as usize].push(k as u32);
            pair_row.entry(key).or_insert(k as u32);
        }
        // The declaration order must be topological, or the sparse propagation
        // could read a source the cut cone has not recomputed yet.
        for row in &edges {
            if row.from >= row.to {
                return Err(ScanError::RecurrentEdge {
                    from: uuid[row.from as usize].clone(),
                    to: uuid[row.to as usize].clone(),
                });
            }
        }
        Ok(Self {
            num_outputs,
            squash,
            bias_f32,
            bias_f64,
            is_constant,
            is_input,
            is_output,
            uuid,
            span_start,
            span_len,
            edges,
            outgoing,
            pair_row,
        })
    }

    /// The absolute index a neuron UUID names, when the creature carries it.
    fn index_of(&self, uuid: &str) -> Option<u32> {
        self.uuid.iter().position(|u| u == uuid).map(|i| i as u32)
    }

    /// `true` when this neuron's activation is fixed by the creature itself:
    /// a constant, or a hidden neuron with nothing to sum.
    fn is_fixed(&self, idx: u32) -> bool {
        self.is_constant[idx as usize]
            || (!self.is_input[idx as usize] && self.span_len[idx as usize] == 0)
    }

    /// The exact value a fixed neuron emits on every record.
    fn fixed_value(&self, idx: u32) -> f32 {
        if self.is_input[idx as usize] {
            return 0.0;
        }
        if self.is_constant[idx as usize] {
            // The forward pass applies IDENTITY's (unbounded) range clamp to a
            // constant's raw bias.
            apply_limit_range(SquashType::Identity, self.bias_f32[idx as usize])
        } else {
            let squash = self.squash[idx as usize].unwrap_or(SquashType::Identity);
            apply_limit_range(squash, apply_squash(squash, self.bias_f32[idx as usize]))
        }
    }

    /// `true` when a cut removing `removed_rows` from target `j` can fold into
    /// its bias: an ordinary squash (the target sums its inputs), or a
    /// non-`IF` aggregate the cut leaves with no inward edge at all (fan-in 1
    /// before the cut — Ockham #196).
    fn target_foldable(&self, j: u32, removed_rows: &[u32]) -> bool {
        let squash = self.squash[j as usize].unwrap_or(SquashType::Identity);
        if squash == SquashType::If {
            return false;
        }
        if !squash.is_aggregate() {
            return true;
        }
        // MINIMUM / MAXIMUM left with nothing read their bias alone (an empty
        // aggregate yields the bias), so the fold stands in exactly. With an
        // inward edge still present a fold is not exact: the aggregate would
        // read the folded bias beside the surviving terms, so the term is
        // dropped instead. Every other aggregate never reaches here: the view
        // refuses it.
        let incoming = self.incoming_rows(j);
        incoming.len() == removed_rows.len() && incoming.iter().all(|k| removed_rows.contains(k))
    }

    /// Compiled rows entering `j`, in span order.
    fn incoming_rows(&self, j: u32) -> Vec<u32> {
        let start = self.span_start[j as usize] as usize;
        let end = start + self.span_len[j as usize] as usize;
        (start..end).map(|k| k as u32).collect()
    }
}

/// A single target's perturbation under one cut.
#[derive(Debug, Clone, Default)]
struct TargetMod {
    /// f64 fold added to the target's bias (`w·μ`, the core bias fold).
    bias_delta: f64,
    /// Compiled rows removed from the target's span.
    removed: Vec<u32>,
    /// Compiled rows kept but contributed by a constant: `(row, term)` where
    /// `term = (w·μ) as f32` — the substitution's normalised contribution.
    replaced: Vec<(u32, f32)>,
}

/// One cut the propagator can run: its targets and their perturbations.
struct CutModel {
    /// Visit key.
    uuid: String,
    /// `neuron` or `synapse`.
    visit: &'static str,
    /// How the transform was modelled.
    model: ScanModel,
    /// The creature's score components after the cut's direct structural
    /// change, so `complexity_penalty` gives the cut's exact complexity.
    after: ScoreComponents,
    /// Per-target perturbations.
    targets: Vec<(u32, TargetMod)>,
    /// An exact transform: no propagation needed, Δerror is exactly `0.0`.
    inert: bool,
}

/// Per-cut, per-record scratch, reused across records.
struct Propagator<'a> {
    view: &'a CompiledView,
    cache: &'a [f32],
    num_neurons: usize,
    row: usize,
    /// Changed neurons and their new activations, in this record's cone. Each
    /// neuron is recomputed at most once per record, so at most one entry.
    overrides: Vec<(u32, f32)>,
    /// Neurons to recompute, smallest index first (a min-heap).
    queue: BinaryHeap<Reverse<u32>>,
    /// The record's outputs before the cut, through the scorer's reduction.
    old_out: Vec<f32>,
    /// The record's outputs after the cut.
    new_out: Vec<f32>,
}

impl<'a> Propagator<'a> {
    fn new(view: &'a CompiledView, cache: &'a [f32], num_neurons: usize) -> Self {
        Self {
            view,
            cache,
            num_neurons,
            row: 0,
            overrides: Vec::with_capacity(16),
            queue: BinaryHeap::new(),
            old_out: Vec::with_capacity(view.num_outputs),
            new_out: Vec::with_capacity(view.num_outputs),
        }
    }

    fn cached(&self, idx: u32) -> f32 {
        self.cache[self.row * self.num_neurons + idx as usize]
    }

    /// The activation a recompute reads for source `from`.
    fn source_act(&self, from: u32) -> f32 {
        for &(idx, act) in &self.overrides {
            if idx == from {
                return act;
            }
        }
        self.cached(from)
    }

    /// Recompute neuron `j` with `m` applied, reading overrides for sources.
    ///
    /// The arithmetic mirrors the compiled forward pass exactly: the same
    /// span order, the same f32 accumulation, the same branch rule
    /// (`condition_sum > 0.0`), the same `apply_limit_range` clamp.
    fn recompute(&self, j: u32, m: &TargetMod) -> f32 {
        let squash = self.view.squash[j as usize].expect("inputs never recompute");
        let start = self.view.span_start[j as usize] as usize;
        let end = start + self.view.span_len[j as usize] as usize;
        // The core fold happens on the f64 bias, then compiles to f32.
        let bias = (self.view.bias_f64[j as usize] + m.bias_delta) as f32;

        let edge_val = |k: usize| -> Option<f32> {
            if m.removed.contains(&(k as u32)) {
                return None;
            }
            let row = &self.view.edges[k];
            match m.replaced.iter().find(|(ek, _)| *ek == k as u32) {
                Some((_, term)) => Some(*term),
                None => Some(self.source_act(row.from) * row.weight),
            }
        };

        match squash {
            SquashType::Minimum => {
                let mut min_val = f32::INFINITY;
                for k in start..end {
                    if let Some(val) = edge_val(k)
                        && val < min_val
                    {
                        min_val = val;
                    }
                }
                let activation = if min_val == f32::INFINITY {
                    bias
                } else {
                    min_val + bias
                };
                apply_limit_range(squash, activation)
            }
            SquashType::Maximum => {
                let mut max_val = f32::NEG_INFINITY;
                for k in start..end {
                    if let Some(val) = edge_val(k)
                        && val > max_val
                    {
                        max_val = val;
                    }
                }
                let activation = if max_val == f32::NEG_INFINITY {
                    bias
                } else {
                    max_val + bias
                };
                apply_limit_range(squash, activation)
            }
            SquashType::If => {
                let mut condition_sum = 0.0f32;
                let mut positive_sum = 0.0f32;
                let mut negative_sum = 0.0f32;
                for (k, edge) in (start..end).zip(&self.view.edges[start..end]) {
                    let Some(val) = edge_val(k) else { continue };
                    match edge.synapse_type {
                        SynapseType::Condition => condition_sum += val,
                        SynapseType::Negative => negative_sum += val,
                        SynapseType::Positive | SynapseType::Standard => positive_sum += val,
                    }
                }
                let activation = if condition_sum > 0.0 {
                    positive_sum + bias
                } else {
                    negative_sum + bias
                };
                apply_limit_range(squash, activation)
            }
            _ => {
                let mut sum = bias;
                for k in start..end {
                    if let Some(val) = edge_val(k) {
                        sum += val;
                    }
                }
                apply_limit_range(squash, apply_squash(squash, sum))
            }
        }
    }

    /// Run one cut over the current record; returns the per-record Δerror and
    /// whether an output moved.
    ///
    /// Every cut target is seeded into the min-heap and recomputed only when it
    /// is popped, with its own [`TargetMod`] (or the default one when the cut
    /// does not touch it). Every edge runs from a smaller index to a larger one,
    /// so when a neuron pops, each changed predecessor is already final, and
    /// every neuron pushed later has a larger index than the one being popped.
    /// A neuron is therefore recomputed once, and a repeat heap entry is
    /// skipped.
    ///
    /// The Δerror is the change in the record's `mse_record`, the same reduction
    /// the baseline sums, over the old and the new output vectors.
    fn propagate_record(&mut self, cut: &CutModel, targets: &[f32]) -> (f64, bool) {
        self.overrides.clear();
        self.queue.clear();
        for (j, _) in &cut.targets {
            self.queue.push(Reverse(*j));
        }
        let default_mod = TargetMod::default();
        let mut touched = false;
        let mut last_popped: Option<u32> = None;
        while let Some(Reverse(j)) = self.queue.pop() {
            if last_popped == Some(j) {
                continue;
            }
            last_popped = Some(j);
            let m = cut
                .targets
                .iter()
                .find(|(t, _)| *t == j)
                .map_or(&default_mod, |(_, m)| m);
            let new_act = self.recompute(j, m);
            if new_act == self.cached(j) {
                continue;
            }
            self.overrides.push((j, new_act));
            if self.view.is_output[j as usize] {
                touched = true;
            }
            for &edge in &self.view.outgoing[j as usize] {
                self.queue.push(Reverse(self.view.edges[edge as usize].to));
            }
        }
        if !touched {
            return (0.0, false);
        }
        let out_start = self.num_neurons - self.view.num_outputs;
        self.old_out.clear();
        self.new_out.clear();
        for idx in out_start..self.num_neurons {
            let old = self.cached(idx as u32);
            let new = self
                .overrides
                .iter()
                .find(|(j, _)| *j as usize == idx)
                .map_or(old, |(_, act)| *act);
            self.old_out.push(old);
            self.new_out.push(new);
        }
        let delta = mse_record(targets, &self.new_out) - mse_record(targets, &self.old_out);
        (delta, true)
    }
}

/// The fold value for the source `idx` of a cut, resolved exactly as the
/// sweep's [`source_value`] resolver does: the creature-fixed value first, the
/// sampled mean second, `None` when nothing was measured.
fn fold_value(
    creature: &CreatureExport,
    view: &CompiledView,
    stats: &ActivationStats,
    idx: u32,
) -> Option<f64> {
    if view.is_fixed(idx) {
        return Some(view.fixed_value(idx) as f64);
    }
    source_value(creature, stats, &view.uuid[idx as usize])
        .map(|v| v.value)
        .filter(|m| m.is_finite())
}

/// The magnitude penalty core charges one weight or bias. Only a NaN is refused,
/// and the incumbent's own finiteness checks and the finite folds rule that out;
/// anything that gets through is an error, never a zero penalty.
fn penalty_of(value: f64) -> Result<f64, ScanError> {
    magnitude_penalty(value).map_err(|e| ScanError::Score(format!("magnitude of {value}: {e}")))
}

/// The squash complexity penalty core charges a neuron declaring `squash`.
///
/// Core keeps its per-squash table private, so the figure is read from core's
/// own [`compute_score_components`] over a one-neuron probe; Ockham holds no
/// copy of the table. Core's scoring charges a name it cannot parse nothing,
/// so the name is parsed first and an unknown one is a [`ScanError::Score`],
/// never a zero penalty.
#[allow(clippy::needless_update)]
fn core_squash_penalty(squash: Option<&str>) -> Result<f64, ScanError> {
    if let Some(name) = squash {
        parse_squash_name(name).map_err(|e| ScanError::Score(format!("squash {name:?}: {e}")))?;
    }
    let probe = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![NeuronExport {
            id: None,
            neuron_type: "hidden".into(),
            uuid: "probe".into(),
            bias: 0.0,
            squash: squash.map(str::to_string),
            ..Default::default()
        }],
        synapses: Vec::new(),
        semantic_version: None,
        forward_only: true,
        memetic: None,
    };
    compute_score_components(&probe)
        .map(|c| c.squash_complexity_penalty)
        .map_err(|e| ScanError::Score(format!("squash {squash:?}: {e}")))
}

/// One cut's direct structural change, in the terms core's complexity formula
/// reads (Issue #321). A cut that strands a target ([`stranded_targets`]) or a
/// source ([`strands_source`]) takes its post-cut components from core instead
/// ([`resolve_cascade_cuts`]), so this delta is the direct change for every
/// other cut.
#[derive(Debug, Clone, Copy, Default)]
struct StructureDelta {
    /// Change in the hidden-and-constant neuron count.
    hidden_neurons: i64,
    /// Change in the synapse count.
    synapses: i64,
    /// Change in the squash complexity penalty sum.
    squash_penalty: f64,
    /// Change in the number of weights and biases the mean is taken over.
    values: i64,
    /// Change in the sum of magnitude penalties over every weight and bias.
    value_penalty_sum: f64,
}

impl StructureDelta {
    /// One synapse of weight `w` removed.
    fn drop_synapse(&mut self, w: f64) -> Result<(), ScanError> {
        self.synapses -= 1;
        self.values -= 1;
        self.value_penalty_sum -= penalty_of(w)?;
        Ok(())
    }

    /// A bias moved from `old` to `new`: a bias fold, or a constant's value.
    fn move_bias(&mut self, old: f64, new: f64) -> Result<(), ScanError> {
        self.value_penalty_sum += penalty_of(new)? - penalty_of(old)?;
        Ok(())
    }

    /// A hidden neuron removed with its bias and squash.
    fn drop_neuron(&mut self, bias: f64, squash: Option<&str>) -> Result<(), ScanError> {
        self.hidden_neurons -= 1;
        self.values -= 1;
        self.value_penalty_sum -= penalty_of(bias)?;
        self.squash_penalty -= core_squash_penalty(squash)?;
        Ok(())
    }
}

/// The score components after one cut: the incumbent's, moved by `delta`.
///
/// `base_values` is the incumbent's weight-and-bias count and `base_value_sum`
/// the sum of its magnitude penalties, both read straight off the creature.
/// `max_weight_bias` and `avg_weight_bias` are carried over unchanged: core's
/// complexity formula does not read them.
fn after_cut(
    base: &ScoreComponents,
    base_values: usize,
    base_value_sum: f64,
    delta: &StructureDelta,
) -> ScoreComponents {
    // A cut only removes what the creature holds, so no count goes negative.
    let values = base_values as i64 + delta.values;
    // Every penalty is non-negative, so a negative sum is only rounding noise
    // from cancelling the removed terms.
    let value_sum = (base_value_sum + delta.value_penalty_sum).max(0.0);
    ScoreComponents {
        hidden_neuron_count: (base.hidden_neuron_count as i64 + delta.hidden_neurons) as usize,
        synapse_count: (base.synapse_count as i64 + delta.synapses) as usize,
        max_weight_bias: base.max_weight_bias,
        avg_weight_bias: base.avg_weight_bias,
        squash_complexity_penalty: base.squash_complexity_penalty + delta.squash_penalty,
        mean_value_penalty: if values > 0 {
            value_sum / values as f64
        } else {
            0.0
        },
    }
}

/// `true` for a hidden neuron: neither an input, an output nor a constant.
fn hidden_neuron(view: &CompiledView, idx: u32) -> bool {
    let i = idx as usize;
    !view.is_input[i] && !view.is_output[i] && !view.is_constant[i]
}

/// The hidden targets that removing the compiled rows `removed` leaves with no
/// inward edge (Issue #321), in compiled-row order without repeats.
///
/// Core's cleanup folds each such neuron: the value it computes from no inward
/// edge (its squashed bias, after any bias fold the cut makes) moves into its
/// outward weights, or the neuron becomes a constant at that value. Either way
/// every reader sees the value the direct cut's propagation already gives the
/// target, so the propagated Δerror stands (to f32 rounding of the moved
/// terms), and only the complexity differs: such a cut takes core's own
/// post-cut components ([`resolve_cascade_cuts`]), and the build is refused if
/// core folds anything else. `ablated` is the neuron the cut itself removes or
/// turns into a constant; it is never counted as stranded.
fn stranded_targets(view: &CompiledView, ablated: Option<u32>, removed: &[u32]) -> Vec<u32> {
    let mut stranded: Vec<u32> = Vec::new();
    for &k in removed {
        let t = view.edges[k as usize].to;
        if Some(t) != ablated
            && !stranded.contains(&t)
            && hidden_neuron(view, t)
            && view.incoming_rows(t).iter().all(|r| removed.contains(r))
        {
            stranded.push(t);
        }
    }
    stranded
}

/// Whether removing the compiled rows `removed` leaves a hidden or constant
/// source with no outward edge (Issue #321).
///
/// Core's cleanup removes such a neuron with its inward edges, so its own
/// feeders may follow. Only dead structure goes: no live neuron reads any of
/// it, so every output is unchanged and the direct cut's propagation stays
/// exact. The complexity does change, so such a cut takes core's own post-cut
/// components ([`resolve_cascade_cuts`]). `ablated` is never counted as stranded.
/// Inputs and outputs are never cleanup's to move.
fn strands_source(view: &CompiledView, ablated: Option<u32>, removed: &[u32]) -> bool {
    removed.iter().any(|&k| {
        let s = view.edges[k as usize].from;
        Some(s) != ablated
            && (hidden_neuron(view, s) || view.is_constant[s as usize])
            && view.outgoing[s as usize]
                .iter()
                .all(|r| removed.contains(r))
    })
}

/// The cut models, the unmodelled visits and the cascade-routed subset of them
/// that [`build_cuts`] returns.
type BuiltCuts = (Vec<CutModel>, Vec<String>, Vec<String>);

/// A stranding cut whose post-cut components core still has to build
/// (Issue #321).
struct PendingCascade {
    /// Position of the cut in the cut list.
    index: usize,
    /// Visit key the sweep proposes the cut under.
    uuid: String,
    /// The kind core must build for the scan's model to hold.
    kind: CandidateKind,
    /// The hidden targets the cut leaves with no inward edge
    /// ([`stranded_targets`]): the only neurons core may fold.
    folds: Vec<String>,
}

/// Core's post-cut components for one stranding cut (Issue #321).
///
/// Returns `Ok(None)` when the prediction must be refused, which is when:
/// - the sweep refuses the cut (`propose` fails; the sweep reports why),
/// - the sweep proposes a different kind of candidate,
/// - core folds a neuron other than a target the cut strands (a stranded
///   target's fold keeps the value the propagator already gives it),
/// - core downgrades an `IF`, or flattens one statically, or restores a role on
///   one, which the propagator does not model.
///
/// Failing to score the built candidate is `Err`, not a refusal.
fn core_after(
    creature: &CreatureExport,
    stats: &ActivationStats,
    merges: &MergeIndex,
    pending: &PendingCascade,
) -> Result<Option<ScoreComponents>, ScanError> {
    let Ok(proposed) = propose(creature, stats, merges, &pending.uuid) else {
        return Ok(None);
    };
    if proposed.kind != pending.kind {
        return Ok(None);
    }
    if let Some(detail) = &proposed.prune
        && rewrites_beyond_the_model(detail, &pending.folds)
    {
        return Ok(None);
    }
    compute_score_components(&proposed.creature)
        .map(Some)
        .map_err(|e| ScanError::Score(format!("visit {}: {e}", pending.uuid)))
}

/// `true` when core's prune `detail` rewrites something the propagator does not
/// model: it folds a neuron other than one of `folds` (the targets the cut
/// strands), or downgrades, statically flattens or restores a role on an `IF`.
fn rewrites_beyond_the_model(detail: &crate::prune::PruneDetail, folds: &[String]) -> bool {
    detail.folded_neurons.iter().any(|n| !folds.contains(n))
        || !detail.downgraded_if_neurons.is_empty()
        || !detail.static_if_neurons.is_empty()
        || !detail.restored_if_roles.is_empty()
}

/// The share of the time left at the scan's start that core's builds of
/// stranding cuts may use: one part in this many.
///
/// The builds run before the first corpus record is read, and on a forest each
/// is a whole-creature cleanup, so left unbounded they can outlast the run
/// (`examples/scan_cascade_bench.rs`). The corpus pass needs the rest.
const BUILD_BUDGET_DIVISOR: u32 = 4;

/// When core's builds of stranding cuts stop: `started` plus a
/// [`BUILD_BUDGET_DIVISOR`]th of the time left to `deadline`, or `None` when the
/// scan has no deadline.
fn build_deadline(started: Instant, deadline: Option<Instant>) -> Option<Instant> {
    deadline.map(|d| started + d.saturating_duration_since(started) / BUILD_BUDGET_DIVISOR)
}

/// Take core's post-cut components for the stranding cuts it builds in time
/// (Issue #321).
///
/// The builds are expensive on a production creature, so they run in parallel;
/// the results are applied in build order, so the output never depends on
/// scheduling. A cut core cannot build as predicted, or whose build is skipped
/// for time (below), moves from `cuts` to `unmodeled` and `cascade`.
///
/// Each build checks `cancel` and `deadline` before it starts, so a run that is
/// cancelled or past its deadline stops within one build per thread. The clock
/// is `Sync`, so the deadline is checked inside the parallel map too. The first
/// error in build order is returned.
///
/// A build is also skipped once `build_deadline` ([`build_deadline`]) has
/// passed: that cut is left unmodelled, as it was before the scan built
/// stranding cuts, so the builds cannot starve the corpus pass of the run's
/// budget. Which cuts are skipped depends on timing, but a skipped cut only
/// loses its prediction, never gains a wrong one.
#[allow(clippy::too_many_arguments)]
fn resolve_cascade_cuts(
    creature: &CreatureExport,
    stats: &ActivationStats,
    merges: &MergeIndex,
    cuts: &mut Vec<CutModel>,
    pending: &[PendingCascade],
    unmodeled: &mut Vec<String>,
    cascade: &mut Vec<String>,
    cancel: &CancelToken,
    clock: &dyn Clock,
    deadline: Option<Instant>,
    build_deadline: Option<Instant>,
) -> Result<(), ScanError> {
    let out_of_time = AtomicUsize::new(0);
    let built = pending
        .par_iter()
        .map(|p| {
            if cancel.is_cancelled() {
                return Err(ScanError::Cancelled);
            }
            let now = clock.now();
            if deadline.is_some_and(|d| now >= d) {
                return Err(ScanError::Deadline);
            }
            if build_deadline.is_some_and(|d| now >= d) {
                out_of_time.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
            core_after(creature, stats, merges, p)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let out_of_time = out_of_time.into_inner();
    if out_of_time > 0 {
        crate::log::warn(&format!(
            "scan: {out_of_time} of {} stranding cuts left unmodelled — core's builds \
             reached their share of the run budget",
            pending.len()
        ));
    }
    let mut refused = vec![false; cuts.len()];
    for (p, after) in pending.iter().zip(built) {
        match after {
            Some(after) => cuts[p.index].after = after,
            None => {
                refused[p.index] = true;
                cascade.push(p.uuid.clone());
                unmodeled.push(p.uuid.clone());
            }
        }
    }
    *cuts = std::mem::take(cuts)
        .into_iter()
        .zip(refused)
        .filter_map(|(cut, refused)| (!refused).then_some(cut))
        .collect();
    Ok(())
}

/// Build every cut model for the incumbent (Issue #321).
///
/// The dispatch mirrors [`crate::sweep::propose`]'s ladder — identity
/// collapse, then merge, then the core prune with constant substitution as the
/// preferred shape when the prune leaves a target uncompensated — so the model
/// predicts the transform the sweep will actually propose. `base` is the
/// incumbent's score components, which every cut's post-cut components move.
///
/// Returns the cut models, the visits left unmodelled, and the subset of those
/// left because core's build of a stranding cut does a rewrite the propagator
/// does not model ([`core_after`]) or was not started in time.
///
/// A cut that strands a target or a source keeps its direct model, and its post-cut
/// components are replaced with core's own once every build is in
/// ([`resolve_cascade_cuts`]), which fails with [`ScanError::Cancelled`] or
/// [`ScanError::Deadline`] when `cancel` or `deadline` trips first. A build not
/// started by `build_deadline` leaves its cut unmodelled instead.
#[allow(clippy::too_many_arguments)]
fn build_cuts(
    creature: &CreatureExport,
    view: &CompiledView,
    stats: &ActivationStats,
    merges: &MergeIndex,
    base: &ScoreComponents,
    cancel: &CancelToken,
    clock: &dyn Clock,
    deadline: Option<Instant>,
    build_deadline: Option<Instant>,
) -> Result<BuiltCuts, ScanError> {
    let mut cuts = Vec::new();
    let mut unmodeled = Vec::new();
    let mut cascade = Vec::new();
    let mut pending: Vec<PendingCascade> = Vec::new();
    let base_values = creature.synapses.len() + creature.neurons.len();
    let mut base_value_sum = 0.0f64;
    for w in creature
        .synapses
        .iter()
        .map(|s| s.weight)
        .chain(creature.neurons.iter().map(|n| n.bias))
    {
        base_value_sum += penalty_of(w)?;
    }

    // --- Synapse visits: the edge ladder, one key per ordered pair. ---
    for key in edge_visits(creature) {
        let Some((from, to)) = parse_synapse_key(&key) else {
            unmodeled.push(key);
            continue;
        };
        let bare = is_bare_deletion_key(&key);
        let Some(&row) = view.pair_row.get(&(from.to_string(), to.to_string())) else {
            unmodeled.push(key);
            continue;
        };
        let edge = view.edges[row as usize];
        let folds = stranded_targets(view, None, &[row]);
        if !folds.is_empty() || strands_source(view, None, &[row]) {
            pending.push(PendingCascade {
                index: cuts.len(),
                uuid: key.clone(),
                kind: CandidateKind::Synapse,
                folds: folds
                    .iter()
                    .map(|&t| view.uuid[t as usize].clone())
                    .collect(),
            });
        }
        let j = edge.to;
        let mut m = TargetMod {
            removed: vec![row],
            ..TargetMod::default()
        };
        let mut model = ScanModel::Prune;
        if !bare {
            // The fold applies where the target can absorb it; a fixed source
            // folds exactly, a measured one folds its sampled mean.
            if view.target_foldable(j, &[row])
                && let Some(mean) = fold_value(creature, view, stats, edge.from)
            {
                m.bias_delta = edge.weight64 * mean;
                if view.is_fixed(edge.from) {
                    model = ScanModel::FoldableConstant;
                }
            }
        }
        let mut delta = StructureDelta::default();
        delta.drop_synapse(edge.weight64)?;
        // An IF whose last condition edge went flattens: core's static-IF
        // rewrite leaves a point-wise squash, which carries no penalty.
        if edge.synapse_type == SynapseType::Condition {
            let incoming = view.incoming_rows(j);
            let other_condition = incoming
                .iter()
                .filter(|k| **k != row)
                .any(|k| view.edges[*k as usize].synapse_type == SynapseType::Condition);
            if !other_condition {
                delta.squash_penalty -= core_squash_penalty(Some("IF"))?;
            }
        }
        let bias = view.bias_f64[j as usize];
        delta.move_bias(bias, bias + m.bias_delta)?;
        cuts.push(CutModel {
            uuid: key,
            visit: "synapse",
            model,
            after: after_cut(base, base_values, base_value_sum, &delta),
            targets: vec![(j, m)],
            inert: false,
        });
    }

    // --- Neuron visits: the identity → merge → prune ladder. ---
    for neuron in creature
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "hidden")
    {
        let uuid = &neuron.uuid;
        // Rung 1: the exact identity collapse.
        if is_identity(creature, uuid)
            && let Ok(collapse) = collapse_identity(creature, uuid, CollapseOptions::default())
        {
            // The collapsed candidate is already built, so its components are
            // core's own: no structural delta to derive.
            match compute_score_components(&collapse.creature) {
                Ok(after) => cuts.push(CutModel {
                    uuid: uuid.clone(),
                    visit: "neuron",
                    model: ScanModel::IdentityCollapse,
                    after,
                    targets: Vec::new(),
                    inert: true,
                }),
                Err(_) => unmodeled.push(uuid.clone()),
            }
            continue;
        }
        // Rung 2: a correlated merge — the scan does not model the merge
        // transform, so the visit stays on the ordinary sweep path.
        if !merges.for_removed(uuid).is_empty() {
            unmodeled.push(uuid.clone());
            continue;
        }
        // Rung 3: the core prune, or the constant substitution the razor
        // prefers when the prune leaves a target uncompensated.
        let Some(n_idx) = view.index_of(uuid) else {
            unmodeled.push(uuid.clone());
            continue;
        };
        let outgoing: Vec<u32> = view.outgoing[n_idx as usize].clone();
        if outgoing.is_empty() {
            // Nothing reads the neuron: the prune would be refused, and the
            // sweep's own walk reports why. Leave it to the sweep.
            unmodeled.push(uuid.clone());
            continue;
        }
        // Group the outgoing rows by target.
        let mut by_target: Vec<(u32, Vec<u32>)> = Vec::new();
        for &k in &outgoing {
            let to = view.edges[k as usize].to;
            match by_target.iter_mut().find(|(t, _)| *t == to) {
                Some((_, rows)) => rows.push(k),
                None => by_target.push((to, vec![k])),
            }
        }
        let mean = stats
            .by_uuid(uuid)
            .map(|s| s.mean)
            .filter(|m| m.is_finite())
            .or_else(|| view.is_fixed(n_idx).then(|| view.fixed_value(n_idx) as f64));
        let fully_compensated = by_target
            .iter()
            .all(|(j, rows)| view.target_foldable(*j, rows));
        let substitute = !fully_compensated && mean.is_some();

        // The rows this cut removes: a substitution keeps every outgoing edge
        // and drops only the inward ones; a prune drops both sides.
        let removed: Vec<u32> = if substitute {
            view.incoming_rows(n_idx)
        } else {
            outgoing
                .iter()
                .copied()
                .chain(view.incoming_rows(n_idx))
                .collect()
        };
        let folds = stranded_targets(view, Some(n_idx), &removed);
        if !folds.is_empty() || strands_source(view, Some(n_idx), &removed) {
            pending.push(PendingCascade {
                index: cuts.len(),
                uuid: uuid.clone(),
                kind: if substitute {
                    CandidateKind::Constant
                } else {
                    CandidateKind::Ablation
                },
                folds: folds
                    .iter()
                    .map(|&t| view.uuid[t as usize].clone())
                    .collect(),
            });
        }

        let mut delta = StructureDelta::default();
        let mut targets = Vec::with_capacity(by_target.len());
        for (j, rows) in by_target {
            if substitute {
                // The substitution keeps every edge; the source now emits its
                // mean, so each row's contribution is that constant through the
                // row's own weight, in the forward pass's f32 arithmetic.
                let constant = mean.expect("substitute implies a mean");
                let constant_act = apply_limit_range(SquashType::Identity, constant as f32);
                targets.push((
                    j,
                    TargetMod {
                        replaced: rows
                            .iter()
                            .map(|k| (*k, constant_act * view.edges[*k as usize].weight))
                            .collect(),
                        ..TargetMod::default()
                    },
                ));
            } else {
                let mut m = TargetMod {
                    removed: rows.clone(),
                    ..TargetMod::default()
                };
                if view.target_foldable(j, &rows)
                    && let Some(mean) = mean
                {
                    m.bias_delta = rows
                        .iter()
                        .map(|k| view.edges[*k as usize].weight64 * mean)
                        .sum();
                }
                let bias = view.bias_f64[j as usize];
                delta.move_bias(bias, bias + m.bias_delta)?;
                // An IF whose last condition edge went flattens. A substitution
                // keeps every edge, so it never flattens a target.
                let incoming = view.incoming_rows(j);
                let remaining_condition = incoming
                    .iter()
                    .filter(|k| !rows.contains(k))
                    .any(|k| view.edges[*k as usize].synapse_type == SynapseType::Condition);
                let had_condition = rows
                    .iter()
                    .any(|k| view.edges[*k as usize].synapse_type == SynapseType::Condition);
                if had_condition && !remaining_condition {
                    delta.squash_penalty -= core_squash_penalty(Some("IF"))?;
                }
                targets.push((j, m));
            }
        }
        if substitute {
            // The source becomes a constant: its squash goes, its bias becomes
            // the mean, and every edge into it is dropped (core's
            // `substitute_constant_target`).
            let constant = mean.expect("substitute implies a mean");
            delta.squash_penalty -= core_squash_penalty(neuron.squash.as_deref())?;
            delta.move_bias(neuron.bias, constant)?;
            for k in view.incoming_rows(n_idx) {
                delta.drop_synapse(view.edges[k as usize].weight64)?;
            }
        } else {
            // Removing the neuron drops the neuron and every incident edge.
            delta.drop_neuron(neuron.bias, neuron.squash.as_deref())?;
            for &k in outgoing.iter().chain(view.incoming_rows(n_idx).iter()) {
                delta.drop_synapse(view.edges[k as usize].weight64)?;
            }
        }
        cuts.push(CutModel {
            uuid: uuid.clone(),
            visit: "neuron",
            model: if substitute {
                ScanModel::Substitute
            } else {
                ScanModel::Prune
            },
            after: after_cut(base, base_values, base_value_sum, &delta),
            targets,
            inert: false,
        });
    }

    resolve_cascade_cuts(
        creature,
        stats,
        merges,
        &mut cuts,
        &pending,
        &mut unmodeled,
        &mut cascade,
        cancel,
        clock,
        deadline,
        build_deadline,
    )?;
    Ok((cuts, unmodeled, cascade))
}

/// The activation cache and the per-cut accumulators one pass fills.
struct PassState<'a> {
    view: &'a CompiledView,
    cuts: &'a [CutModel],
    num_neurons: usize,
    num_outputs: usize,
    /// Row-major activation cache: `rows × num_neurons` f32.
    cache: Vec<f32>,
    /// Row-major expected outputs: `rows × num_outputs` f32.
    targets: Vec<f32>,
    /// Per cut: accumulated `(Δmse sum, records touched)`.
    per_cut: PerCutAccum,
}

/// Per-cut accumulators over one pass: `(Δmse sum, records touched)`.
type PerCutAccum = Vec<(f64, u64)>;

impl PassState<'_> {
    fn new<'a>(view: &'a CompiledView, cuts: &'a [CutModel]) -> PassState<'a> {
        let num_neurons = view.squash.len();
        PassState {
            view,
            cuts,
            num_neurons,
            num_outputs: view.num_outputs,
            cache: Vec::new(),
            targets: Vec::new(),
            per_cut: vec![(0.0, 0); cuts.len()],
        }
    }

    fn rows(&self) -> usize {
        self.cache.len() / self.num_neurons
    }

    /// Run every non-inert cut over every record of the block, in parallel.
    fn flush(&mut self) {
        let rows = self.rows();
        if rows == 0 {
            return;
        }
        let block_cache = std::mem::take(&mut self.cache);
        let block_targets = std::mem::take(&mut self.targets);
        let block: Vec<(f64, u64)> = self
            .cuts
            .par_iter()
            .map(|cut| {
                if cut.inert {
                    return (0.0f64, 0u64);
                }
                let mut p = Propagator::new(self.view, &block_cache, self.num_neurons);
                let mut sum = 0.0f64;
                let mut touched = 0u64;
                for row in 0..rows {
                    p.row = row;
                    let target_row =
                        &block_targets[row * self.num_outputs..(row + 1) * self.num_outputs];
                    let (d, t) = p.propagate_record(cut, target_row);
                    sum += d;
                    touched += u64::from(t);
                }
                (sum, touched)
            })
            .collect();
        for (i, (sum, touched)) in block.into_iter().enumerate() {
            self.per_cut[i].0 += sum;
            self.per_cut[i].1 += touched;
        }
        self.cache = block_cache;
        self.targets = block_targets;
        self.cache.clear();
        self.targets.clear();
    }
}

/// Scan the whole corpus: build the activation cache block by block, run every
/// cut over every record in parallel, and accumulate the Δerror per cut.
///
/// Returns `(baseline_mse_sum, record_count, per-cut (Δmse_sum, touched))`.
#[allow(clippy::too_many_arguments)]
fn run_pass(
    creature: &CreatureExport,
    view: &CompiledView,
    cuts: &[CutModel],
    training_dir: &Path,
    corpus: &CorpusInfo,
    block_records: usize,
    cancel: &CancelToken,
    clock: &dyn Clock,
    deadline: Option<Instant>,
) -> Result<(f64, u64, PerCutAccum), ScanError> {
    let config = TrainingDataConfig::new(corpus.input_count, corpus.output_count);
    let num_neurons = view.squash.len();
    let mut network = compile_creature(creature).map_err(|e| ScanError::Compile(e.to_string()))?;
    let mut state = PassState::new(view, cuts);
    let mut baseline_mse_sum = 0.0f64;
    let mut record_count = 0u64;

    for_each_chunk(training_dir, &config, 4096, |chunk| {
        for r in 0..chunk.records {
            if cancel.is_cancelled() {
                return Err("cancelled".into());
            }
            if deadline.is_some_and(|d| clock.now() >= d) {
                return Err("deadline".into());
            }
            if state.rows() >= block_records {
                state.flush();
            }
            let inputs = &chunk.inputs[r * corpus.input_count..(r + 1) * corpus.input_count];
            let mut out_buf = vec![0.0f32; corpus.output_count];
            network.activate_into(inputs, &mut out_buf);
            // The activations buffer holds the whole record, inputs included.
            let activations = network.activations();
            state.cache.extend_from_slice(activations);
            state.targets.extend_from_slice(
                &chunk.targets[r * corpus.output_count..(r + 1) * corpus.output_count],
            );
            // The same per-record error the scorer reads, off the same buffer.
            let row_start = (state.rows() - 1) * num_neurons;
            let out = &state.cache
                [row_start + num_neurons - corpus.output_count..row_start + num_neurons];
            baseline_mse_sum += mse_record(
                &chunk.targets[r * corpus.output_count..(r + 1) * corpus.output_count],
                out,
            );
            record_count += 1;
        }
        Ok(())
    })
    .map_err(|e| {
        if e == "cancelled" {
            ScanError::Cancelled
        } else if e == "deadline" {
            ScanError::Deadline
        } else {
            ScanError::Corpus(e)
        }
    })?;
    state.flush();
    Ok((baseline_mse_sum, record_count, state.per_cut))
}

/// Run the full-corpus feasibility scan over `incumbent` (Issue #321).
///
/// `baseline_error` / `baseline_complexity_penalty` come from the run's own
/// authoritative baseline; the growth cost every prediction is expressed in is
/// inferred from the penalty and the incumbent's score components.
///
/// `back_test_rows` carries previously full-scored single-synapse cuts
/// `(visit key, recorded full Δscore, accepted)` from the learnings cache.
///
/// `deadline` is checked on every record alongside `cancel`: a scan that
/// reaches it returns [`ScanError::Deadline`] (Issue #321).
#[allow(clippy::too_many_arguments)]
pub fn scan_feasibility(
    clock: &dyn Clock,
    incumbent: &CreatureExport,
    checksum: &str,
    stats: &ActivationStats,
    merges: &MergeIndex,
    training_dir: &Path,
    corpus: &CorpusInfo,
    baseline_error: f64,
    baseline_complexity_penalty: f64,
    cost_name: Option<&str>,
    block_records: usize,
    back_test_rows: &[(String, f64, bool)],
    cancel: &CancelToken,
    deadline: Option<Instant>,
) -> Result<ScanOutcome, ScanError> {
    let started = clock.now();
    match cost_name {
        Some("MSE") | Some("RMSE") => {}
        Some(other) => return Err(ScanError::UnsupportedCost(other.to_string())),
        None => return Err(ScanError::CostNotReported),
    }
    if block_records == 0 {
        return Err(ScanError::Corpus("--scan-block-records must be > 0".into()));
    }

    // The growth cost the scorer applied, inferred from the incumbent's own
    // baseline: cp = gc · complexity_penalty(components, 1.0).
    let components =
        compute_score_components(incumbent).map_err(|e| ScanError::GrowthCost(e.to_string()))?;
    let unit_penalty = complexity_penalty(&components, 1.0);
    let growth_cost = if unit_penalty > 0.0 {
        baseline_complexity_penalty / unit_penalty
    } else {
        0.0
    };
    if !growth_cost.is_finite() || growth_cost < 0.0 {
        return Err(ScanError::GrowthCost(format!(
            "baseline complexityPenalty {} over unit penalty {}",
            baseline_complexity_penalty, unit_penalty
        )));
    }

    let view = CompiledView::build(incumbent)?;
    let (cuts, unmodeled, cascade_unmodeled) = build_cuts(
        incumbent,
        &view,
        stats,
        merges,
        &components,
        cancel,
        clock,
        deadline,
        build_deadline(started, deadline),
    )?;
    // The incumbent's complexity under the inferred growth cost; every cut's
    // Δcomplexity is the post-cut complexity less this.
    let before_complexity = complexity_penalty(&components, growth_cost);
    if cuts.is_empty() {
        return Err(ScanError::Corpus(
            "the creature carries no scan-eligible visits".into(),
        ));
    }

    let (baseline_mse_sum, record_count, per_cut) = run_pass(
        incumbent,
        &view,
        &cuts,
        training_dir,
        corpus,
        block_records,
        cancel,
        clock,
        deadline,
    )?;
    if cancel.is_cancelled() {
        return Err(ScanError::Cancelled);
    }
    let n = record_count.max(1) as f64;
    let baseline_mse = baseline_mse_sum / n;

    // Assemble predictions, best first.
    let mut predictions = Vec::with_capacity(cuts.len());
    for (cut, (delta_mse_sum, touched)) in cuts.iter().zip(per_cut) {
        // MSE: error = mean(mse). RMSE: error = sqrt(mean(mse)) — the shared
        // finaliser, so the Δ is exact from the same sums.
        let delta_error = match cost_name {
            Some("RMSE") => {
                ((baseline_mse_sum + delta_mse_sum).max(0.0) / n).sqrt()
                    - (baseline_mse_sum / n).sqrt()
            }
            _ => delta_mse_sum / n,
        };
        let delta_complexity = complexity_penalty(&cut.after, growth_cost) - before_complexity;
        let delta_score = -delta_error - delta_complexity;
        // Hidden neurons plus a tenth of each synapse, as the scorer's growth
        // units count them.
        let growth_units_delta = (cut.after.hidden_neuron_count as f64
            - components.hidden_neuron_count as f64)
            + (cut.after.synapse_count as f64 - components.synapse_count as f64) / 10.0;
        predictions.push(Prediction {
            uuid: cut.uuid.clone(),
            visit: cut.visit.to_string(),
            model: cut.model,
            delta_error,
            delta_score,
            growth_units_delta,
            records_touched: touched,
        });
    }
    predictions.sort_by(|a, b| {
        b.delta_score
            .partial_cmp(&a.delta_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.uuid.cmp(&b.uuid))
    });

    // Back-test against previously full-scored single-synapse cuts.
    let by_uuid: HashMap<&str, &Prediction> =
        predictions.iter().map(|p| (p.uuid.as_str(), p)).collect();
    let mut wins: Vec<f64> = Vec::new();
    let mut losses: Vec<f64> = Vec::new();
    let mut gap_sum = 0.0f64;
    let mut gap_max = 0.0f64;
    let mut matched = 0usize;
    for (uuid, full_delta, accepted) in back_test_rows {
        let Some(pred) = by_uuid.get(uuid.as_str()) else {
            continue;
        };
        matched += 1;
        let gap = (pred.delta_score - full_delta).abs();
        gap_sum += gap;
        gap_max = gap_max.max(gap);
        if *accepted {
            wins.push(pred.delta_score);
        } else {
            losses.push(pred.delta_score);
        }
    }
    let back_test = BackTest {
        rows: back_test_rows.len(),
        matched,
        mean_abs_gap: if matched == 0 {
            0.0
        } else {
            gap_sum / matched as f64
        },
        max_abs_gap: gap_max,
        auc: crate::model::auc(&wins, &losses),
    };

    Ok(ScanOutcome {
        format_version: SCAN_FORMAT_VERSION,
        incumbent_checksum: checksum.to_string(),
        corpus_identity: corpus.identity.clone(),
        stats_tag: stats.sample.tag(),
        record_count,
        // Finalised as the scorer reports it, so the run's gap check compares
        // like with like: the RMSE of the same sums the Δerror is taken over.
        baseline_error: match cost_name {
            Some("RMSE") => baseline_mse.sqrt(),
            _ => baseline_mse,
        },
        scored_baseline_error: baseline_error,
        growth_cost,
        cost_name: cost_name.map(str::to_string),
        baseline_complexity_penalty,
        predictions,
        unmodeled,
        cascade_unmodeled,
        back_test,
        ms: clock.now().saturating_duration_since(started).as_millis() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ManualClock;
    use crate::corpus::{CorpusInfo, write_bin_file};
    use crate::fixtures::{creature, neuron, synapse, typed_synapse};
    use crate::incumbent::Incumbent;
    use crate::stats::SampleSpec;
    use crate::sweep::synapse_key;

    fn tiny_corpus(dir: &Path, rows: &[(f32, f32)]) -> CorpusInfo {
        let records: Vec<(Vec<f32>, Vec<f32>)> =
            rows.iter().map(|(x, y)| (vec![*x], vec![*y])).collect();
        write_bin_file(&dir.join("0.bin"), &records).unwrap();
        CorpusInfo {
            identity: "tiny".into(),
            record_count: rows.len() as u64,
            file_count: 1,
            input_count: 1,
            output_count: 1,
        }
    }

    fn two_input_corpus(dir: &Path, rows: &[(f32, f32, f32)]) -> CorpusInfo {
        let records: Vec<(Vec<f32>, Vec<f32>)> = rows
            .iter()
            .map(|(a, b, y)| (vec![*a, *b], vec![*y]))
            .collect();
        write_bin_file(&dir.join("0.bin"), &records).unwrap();
        CorpusInfo {
            identity: "tiny-two".into(),
            record_count: rows.len() as u64,
            file_count: 1,
            input_count: 2,
            output_count: 1,
        }
    }

    /// Mean MSE over the corpus for `creature`, using the scalar forward pass
    /// exactly as the scan's cache does.
    fn mean_error(creature: &CreatureExport, dir: &Path, corpus: &CorpusInfo) -> f64 {
        let config = TrainingDataConfig::new(corpus.input_count, corpus.output_count);
        let mut net = compile_creature(creature).unwrap();
        let mut sum = 0.0f64;
        let mut n = 0u64;
        for_each_chunk(dir, &config, 4096, |chunk| {
            for r in 0..chunk.records {
                let inputs = &chunk.inputs[r * corpus.input_count..(r + 1) * corpus.input_count];
                let mut out = vec![0.0f32; corpus.output_count];
                net.activate_into(inputs, &mut out);
                let targets =
                    &chunk.targets[r * corpus.output_count..(r + 1) * corpus.output_count];
                sum += mse_record(targets, &out);
                n += 1;
            }
            Ok(())
        })
        .unwrap();
        sum / n as f64
    }

    fn measure(creature: &CreatureExport, dir: &Path, corpus: &CorpusInfo) -> ActivationStats {
        let incumbent = Incumbent::from_creature(creature.clone(), "fixture").unwrap();
        crate::stats::ensure_activation_stats(
            &incumbent,
            dir,
            corpus,
            dir,
            4096,
            &SampleSpec::full(),
        )
        .unwrap()
    }

    fn run_scan(
        creature: &CreatureExport,
        dir: &Path,
        corpus: &CorpusInfo,
        stats: &ActivationStats,
    ) -> ScanOutcome {
        scan_feasibility(
            &ManualClock::new(),
            creature,
            "test-checksum",
            stats,
            MergeIndex::empty(),
            dir,
            corpus,
            0.1,
            1e-8,
            Some("MSE"),
            8,
            &[],
            &CancelToken::new(),
            None,
        )
        .unwrap()
    }

    /// [`run_scan`] at a growth cost of 0.01, large enough that the complexity
    /// change is compared at 1e-12.
    fn run_scan_at_growth(
        creature: &CreatureExport,
        dir: &Path,
        corpus: &CorpusInfo,
        stats: &ActivationStats,
    ) -> ScanOutcome {
        let before = compute_score_components(creature).unwrap();
        let baseline_penalty = complexity_penalty(&before, 0.01);
        scan_feasibility(
            &ManualClock::new(),
            creature,
            "test-checksum",
            stats,
            MergeIndex::empty(),
            dir,
            corpus,
            0.1,
            baseline_penalty,
            Some("MSE"),
            8,
            &[],
            &CancelToken::new(),
            None,
        )
        .unwrap()
    }

    fn identity_fixture() -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "h", 0.5, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![synapse("input-0", "h", 2.0), synapse("h", "output-0", 1.0)],
        )
    }

    /// MEAN is retired family-wide (NEAT-AI-core #975). The pinned core still
    /// parses the name, so the scan's own guard must refuse it — never
    /// propagate it, never estimate it. A core from 0.43.0 refuses the name
    /// itself, which surfaces as `Compile` (as HYPOT does), so either refusal
    /// passes and the test survives the next pin bump.
    #[test]
    fn a_mean_neuron_is_refused_as_an_unsupported_squash() {
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h", 0.0, Some("MEAN")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![synapse("input-0", "h", 1.0), synapse("h", "output-0", 1.0)],
        );
        let err = CompiledView::build(&creature).unwrap_err();
        assert!(
            matches!(
                &err,
                ScanError::UnsupportedSquash { uuid, squash } if uuid == "h" && squash == "MEAN"
            ) || matches!(&err, ScanError::Compile(_)),
            "MEAN must be refused, got {err:?}"
        );
    }

    #[test]
    fn an_unknown_aggregate_fails_loudly() {
        // HYPOT is deprecated and neat-core's name parser refuses it outright,
        // so this fails as Compile before the scan's own guard is reached. The
        // guard itself refuses an aggregate the parser accepts but the
        // propagator does not implement (MEAN today) — never an estimate.
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h", 0.0, Some("HYPOT")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![synapse("input-0", "h", 1.0), synapse("h", "output-0", 1.0)],
        );
        let err = CompiledView::build(&creature).unwrap_err();
        assert!(
            matches!(err, ScanError::Compile(_)),
            "the deprecated name is refused at compile: {err}"
        );
    }

    #[test]
    fn a_cut_that_strands_its_hidden_source_is_predicted_with_cores_cascade() {
        let tmp = tempfile::tempdir().unwrap();
        // h_src's only outward edge is h_src→output-0. Cutting it leaves h_src
        // with nothing to feed, so core's cleanup removes it. That is dead
        // structure: no output moves, so the cut is predicted with core's own
        // post-cut components.
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_src", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_src", 1.0),
                synapse("h_src", "output-0", 1.0),
                synapse("input-0", "output-0", 0.5),
            ],
        );
        let corpus = tiny_corpus(tmp.path(), &[(-1.0, 0.0), (1.0, 1.0)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let baseline = mean_error(&creature, tmp.path(), &corpus);
        let outcome = run_scan_at_growth(&creature, tmp.path(), &corpus, &stats);

        let stranding = synapse_key("h_src", "output-0");
        assert!(
            !outcome.unmodeled.contains(&stranding),
            "{:?}",
            outcome.unmodeled
        );
        assert!(
            !outcome.cascade_unmodeled.contains(&stranding),
            "{:?}",
            outcome.cascade_unmodeled
        );
        let pred = outcome
            .prediction(&stranding)
            .expect("the stranding cut is predicted");

        // The sibling cut strands nothing (an input source into an output) and
        // stays predicted.
        let sibling = synapse_key("input-0", "output-0");
        assert!(outcome.prediction(&sibling).is_some());
        assert!(!outcome.cascade_unmodeled.contains(&sibling));

        let proposed = crate::sweep::propose(
            &creature,
            &stats,
            crate::signature::MergeIndex::empty(),
            &stranding,
        )
        .expect("the razor proposes the prune");
        let actual_delta = mean_error(&proposed.creature, tmp.path(), &corpus) - baseline;
        assert!(
            (pred.delta_error - actual_delta).abs() < 1e-7,
            "predicted {} vs applied {actual_delta}",
            pred.delta_error
        );
        // Δcomplexity is core's own figure for the applied candidate.
        let before = compute_score_components(&creature).unwrap();
        let after = compute_score_components(&proposed.creature).unwrap();
        let core_delta = complexity_penalty(&after, outcome.growth_cost)
            - complexity_penalty(&before, outcome.growth_cost);
        let predicted_delta = -pred.delta_score - pred.delta_error;
        assert!(
            (predicted_delta - core_delta).abs() < 1e-12,
            "predicted Δcomplexity {predicted_delta} vs core {core_delta}"
        );

        // The applied prune does remove h_src, so the routing reflects core.
        let built = crate::prune::prune_edge(
            &creature,
            "h_src",
            "output-0",
            stats.by_uuid("h_src").map(|s| s.mean),
            stats.by_uuid("h_src"),
        )
        .expect("the prune builds");
        assert!(built.creature.neurons.iter().all(|n| n.uuid != "h_src"));
    }

    #[test]
    fn an_rmse_scan_reports_the_finalised_baseline_error() {
        let tmp = tempfile::tempdir().unwrap();
        // The output is 0 on every record (x = 0, bias 0), so the squared errors
        // are (1 - 0)² = 1 and (3 - 0)² = 9: MSE mean (1 + 9) / 2 = 5, and the
        // RMSE the scorer reports is sqrt(5).
        let creature = creature(
            1,
            1,
            vec![neuron("output", "output-0", 0.0, Some("IDENTITY"))],
            vec![synapse("input-0", "output-0", 1.0)],
        );
        let corpus = tiny_corpus(tmp.path(), &[(0.0, 1.0), (0.0, 3.0)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let outcome = scan_feasibility(
            &ManualClock::new(),
            &creature,
            "test-checksum",
            &stats,
            MergeIndex::empty(),
            tmp.path(),
            &corpus,
            2.236_067_977_499_79,
            1e-8,
            Some("RMSE"),
            8,
            &[],
            &CancelToken::new(),
            None,
        )
        .unwrap();
        assert_eq!(outcome.record_count, 2);
        assert!(
            (outcome.baseline_error - 2.236_067_977_499_79).abs() < 1e-12,
            "RMSE baseline {} is not sqrt(5)",
            outcome.baseline_error
        );
        assert!(
            (outcome.baseline_error - 5.0).abs() > 1.0,
            "the MSE mean {} leaked into an RMSE baseline",
            outcome.baseline_error
        );
    }

    #[test]
    fn a_maximum_target_drop_matches_the_core_prune() {
        let tmp = tempfile::tempdir().unwrap();
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_src", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_max", 0.0, Some("MAXIMUM")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_src", 1.0),
                synapse("h_src", "h_max", 1.0),
                synapse("input-0", "h_max", 2.0),
                synapse("h_max", "output-0", 1.0),
                // h_src keeps a second outward edge, so the cut strands nothing
                // and the second edge keeps it a direct prediction without core's
                // cascade.
                synapse("h_src", "output-0", 0.5),
            ],
        );
        let corpus = tiny_corpus(tmp.path(), &[(-1.0, 0.0), (1.0, 2.0)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let baseline = mean_error(&creature, tmp.path(), &corpus);
        let outcome = run_scan(&creature, tmp.path(), &corpus, &stats);
        let pred = outcome
            .prediction(&synapse_key("h_src", "h_max"))
            .expect("scanned");
        assert_eq!(pred.model, ScanModel::Prune);
        // The applied prune drops the term at the MAXIMUM (an aggregate with
        // an edge left); the prediction must match that creature per record.
        let built = crate::prune::prune_edge(
            &creature,
            "h_src",
            "h_max",
            stats.by_uuid("h_src").map(|s| s.mean),
            stats.by_uuid("h_src"),
        )
        .expect("the prune builds");
        let candidate_error = mean_error(&built.creature, tmp.path(), &corpus);
        let actual_delta = candidate_error - baseline;
        assert!(
            (pred.delta_error - actual_delta).abs() < 1e-7,
            "predicted {} vs applied {actual_delta}",
            pred.delta_error
        );
    }

    #[test]
    fn a_recurrent_creature_fails_loudly() {
        // h2 reads h1; h1 reads h2 — the declaration order is not topological.
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("IDENTITY")),
                neuron("hidden", "h2", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("h2", "h1", 1.0),
                synapse("h1", "h2", 1.0),
                synapse("h2", "output-0", 1.0),
            ],
        );
        let err = CompiledView::build(&creature).unwrap_err();
        assert!(matches!(err, ScanError::RecurrentEdge { .. }), "{err}");
    }

    #[test]
    fn an_unsupported_cost_fails_loudly() {
        let tmp = tempfile::tempdir().unwrap();
        let creature = identity_fixture();
        let corpus = tiny_corpus(tmp.path(), &[(-1.0, 0.0), (0.0, 0.5), (1.0, 1.0)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let err = scan_feasibility(
            &ManualClock::new(),
            &creature,
            "checksum",
            &stats,
            MergeIndex::empty(),
            tmp.path(),
            &corpus,
            0.1,
            1e-8,
            Some("MAE"),
            8,
            &[],
            &CancelToken::new(),
            None,
        )
        .unwrap_err();
        assert!(matches!(err, ScanError::UnsupportedCost(_)), "{err}");
        assert!(err.to_string().contains("MAE"), "{err}");
    }

    #[test]
    fn a_scorer_that_reports_no_cost_fails_loudly() {
        // No cost name is never read as MSE: an RMSE scorer that left it out
        // would get MSE-scaled predictions.
        let tmp = tempfile::tempdir().unwrap();
        let creature = identity_fixture();
        let corpus = tiny_corpus(tmp.path(), &[(-1.0, 0.0), (0.0, 0.5), (1.0, 1.0)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let err = scan_feasibility(
            &ManualClock::new(),
            &creature,
            "checksum",
            &stats,
            MergeIndex::empty(),
            tmp.path(),
            &corpus,
            0.1,
            1e-8,
            None,
            8,
            &[],
            &CancelToken::new(),
            None,
        )
        .unwrap_err();
        assert_eq!(err, ScanError::CostNotReported);
        assert!(err.to_string().contains("no cost function"), "{err}");
    }

    #[test]
    fn core_may_fold_only_the_targets_the_cut_strands() {
        let folds = vec!["h_t".to_string()];
        let mut detail = crate::prune::PruneDetail::default();
        assert!(!rewrites_beyond_the_model(&detail, &folds));
        // Folding the stranded target is what the propagator models.
        detail.folded_neurons = vec!["h_t".into()];
        assert!(!rewrites_beyond_the_model(&detail, &folds));
        // Any other fold is a rewrite the scan does not predict.
        detail.folded_neurons = vec!["h_t".into(), "h_other".into()];
        assert!(rewrites_beyond_the_model(&detail, &folds));
        detail.folded_neurons = vec!["h_t".into()];
        assert!(rewrites_beyond_the_model(&detail, &[]));
        // An `IF` downgrade is refused even beside a modelled fold.
        detail.downgraded_if_neurons = vec!["h_if".into()];
        assert!(rewrites_beyond_the_model(&detail, &folds));
    }

    #[test]
    fn a_cut_whose_core_build_flattens_an_if_is_unmodeled_not_predicted() {
        let tmp = tempfile::tempdir().unwrap();
        // `h_c` feeds `gate` only as its condition, and has no other outward
        // edge. Cutting that edge strands `h_c` (so the cut takes core's build)
        // and leaves `gate` with no condition, which core resolves by flattening
        // the `IF` statically: a rewrite the propagator does not model.
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_c", 0.0, Some("IDENTITY")),
                neuron("hidden", "gate", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_c", 1.0),
                typed_synapse("h_c", "gate", 1.0, "condition"),
                typed_synapse("input-0", "gate", 2.0, "positive"),
                typed_synapse("input-0", "gate", 3.0, "negative"),
                synapse("gate", "output-0", 1.0),
                synapse("input-0", "output-0", 0.5),
            ],
        );
        let corpus = tiny_corpus(tmp.path(), &[(-1.0, 0.0), (1.0, 1.0), (0.25, 0.5)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let refused = synapse_key("h_c", "gate");

        // Positive control: core does build this cut, and does flatten the `IF`,
        // so it is the refusal rule that routes the visit and not a failed build.
        let proposed = crate::sweep::propose(
            &creature,
            &stats,
            crate::signature::MergeIndex::empty(),
            &refused,
        )
        .expect("the razor proposes the prune");
        let detail = proposed.prune.as_ref().expect("a prune candidate");
        assert!(
            !detail.static_if_neurons.is_empty(),
            "core flattens the IF statically: {detail:?}"
        );

        let outcome = run_scan_at_growth(&creature, tmp.path(), &corpus, &stats);
        assert!(
            outcome.unmodeled.contains(&refused),
            "{:?}",
            outcome.unmodeled
        );
        assert!(
            outcome.cascade_unmodeled.contains(&refused),
            "{:?}",
            outcome.cascade_unmodeled
        );
        assert!(outcome.prediction(&refused).is_none());

        // A sibling cut on the same creature strands nothing and stays
        // predicted, so the refusal removed exactly the one cut.
        let sibling = synapse_key("input-0", "output-0");
        assert!(outcome.prediction(&sibling).is_some());
        assert!(!outcome.unmodeled.contains(&sibling));
        assert!(!outcome.cascade_unmodeled.contains(&sibling));
    }

    #[test]
    fn a_stranding_cut_not_built_in_time_is_unmodeled_and_the_rest_are_kept() {
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_src", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_src", 1.0),
                synapse("h_src", "output-0", 1.0),
                synapse("input-0", "output-0", 0.5),
            ],
        );
        let stats = ActivationStats::empty();
        let view = CompiledView::build(&creature).unwrap();
        let base = compute_score_components(&creature).unwrap();
        let clock = ManualClock::new();
        let stranding = synapse_key("h_src", "output-0");
        let sibling = synapse_key("input-0", "output-0");
        let build = |build_deadline: Option<Instant>| {
            build_cuts(
                &creature,
                &view,
                &stats,
                MergeIndex::empty(),
                &base,
                &CancelToken::new(),
                &clock,
                Some(clock.now() + std::time::Duration::from_secs(3600)),
                build_deadline,
            )
            .unwrap()
        };
        let keyed =
            |cuts: &[CutModel]| -> Vec<String> { cuts.iter().map(|c| c.uuid.clone()).collect() };

        // Positive control: with time left the stranding cut is built and kept.
        let (cuts, unmodeled, cascade) =
            build(Some(clock.now() + std::time::Duration::from_secs(60)));
        assert!(keyed(&cuts).contains(&stranding), "{:?}", keyed(&cuts));
        assert!(unmodeled.is_empty(), "{unmodeled:?}");
        assert!(cascade.is_empty(), "{cascade:?}");

        // Past its share of the budget the builds are skipped: both cuts that
        // strand `h_src` (its only inward and its only outward edge) are
        // unmodelled, and the cut that strands nothing needs no build and stays.
        let target_stranding = synapse_key("input-0", "h_src");
        let (cuts, unmodeled, cascade) = build(Some(clock.now()));
        assert!(!keyed(&cuts).contains(&stranding), "{:?}", keyed(&cuts));
        assert!(!keyed(&cuts).contains(&target_stranding));
        assert!(keyed(&cuts).contains(&sibling), "{:?}", keyed(&cuts));
        let mut expected = vec![target_stranding, stranding];
        expected.sort();
        let mut unmodeled_sorted = unmodeled.clone();
        unmodeled_sorted.sort();
        assert_eq!(unmodeled_sorted, expected);
        assert_eq!(cascade, unmodeled);
    }

    #[test]
    fn the_build_deadline_is_a_share_of_the_time_left_and_none_without_a_deadline() {
        let clock = ManualClock::new();
        let started = clock.now();
        assert_eq!(build_deadline(started, None), None);
        assert_eq!(
            build_deadline(started, Some(started + std::time::Duration::from_secs(400))),
            Some(started + std::time::Duration::from_secs(100))
        );
        // A deadline already behind the start leaves no time to build in.
        clock.advance(std::time::Duration::from_secs(10));
        assert_eq!(
            build_deadline(clock.now(), Some(started)),
            Some(clock.now())
        );
    }

    #[test]
    fn an_unknown_synapse_type_code_is_refused_not_defaulted() {
        // Core's own codes are 0 to 3; any other is refused (the caller turns
        // the `None` into `ScanError::Compile`), never read as `Standard`.
        assert_eq!(synapse_type_of(0), Some(SynapseType::Standard));
        assert_eq!(synapse_type_of(1), Some(SynapseType::Condition));
        assert_eq!(synapse_type_of(2), Some(SynapseType::Negative));
        assert_eq!(synapse_type_of(3), Some(SynapseType::Positive));
        for code in [4u8, 7, 255] {
            assert_eq!(synapse_type_of(code), None, "code {code}");
        }
    }

    #[test]
    fn a_penalty_core_cannot_compute_fails_with_a_score_error() {
        // A non-finite magnitude and an unknown squash name are `Score` errors,
        // never a zero penalty.
        let err = penalty_of(f64::NAN).unwrap_err();
        assert!(matches!(err, ScanError::Score(_)), "{err}");
        assert!(err.to_string().contains("magnitude"), "{err}");
        let err = core_squash_penalty(Some("NOT_A_SQUASH")).unwrap_err();
        assert!(matches!(err, ScanError::Score(_)), "{err}");
        assert!(err.to_string().contains("NOT_A_SQUASH"), "{err}");
    }

    #[test]
    fn a_prune_model_matches_the_core_prune_per_record() {
        let tmp = tempfile::tempdir().unwrap();
        // h keeps a second inward edge from input-1, so cutting input-0→h
        // leaves it an inward edge and strands nothing (a hidden neuron left
        // with no inward edge is folded by core and takes core's complexity).
        let creature = creature(
            2,
            1,
            vec![
                neuron("hidden", "h", 0.5, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h", 2.0),
                synapse("input-1", "h", 1.0),
                synapse("h", "output-0", 1.0),
            ],
        );
        let corpus = two_input_corpus(
            tmp.path(),
            &[(-1.0, 0.5, 0.0), (0.0, 0.0, 0.5), (1.0, -1.0, 1.0)],
        );
        let stats = measure(&creature, tmp.path(), &corpus);
        let baseline = mean_error(&creature, tmp.path(), &corpus);
        let outcome = run_scan(&creature, tmp.path(), &corpus, &stats);
        assert_eq!(outcome.record_count, 3);
        let pred = outcome
            .prediction(&synapse_key("input-0", "h"))
            .expect("the edge is scanned");
        assert_eq!(pred.model, ScanModel::Prune);
        assert_eq!(pred.visit, "synapse");
        assert_eq!(pred.growth_units_delta, -0.1);
        // The miniature calibration check: build the applied candidate the
        // sweep would propose and score it per record; the prediction must
        // agree to f32 accumulation noise.
        let built = crate::prune::prune_edge(
            &creature,
            "input-0",
            "h",
            stats.input_by_uuid("input-0").map(|s| s.mean),
            stats.input_by_uuid("input-0"),
        )
        .expect("the prune builds");
        let candidate_error = mean_error(&built.creature, tmp.path(), &corpus);
        let actual_delta = candidate_error - baseline;
        assert!(
            (pred.delta_error - actual_delta).abs() < 1e-7,
            "predicted {} vs applied {actual_delta}",
            pred.delta_error
        );
    }

    #[test]
    fn an_if_condition_cut_models_the_flatten_per_record() {
        let tmp = tempfile::tempdir().unwrap();
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_if", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                typed_synapse("input-0", "h_if", 1.0, "condition"),
                typed_synapse("input-0", "h_if", 2.0, "positive"),
                typed_synapse("input-0", "h_if", 3.0, "negative"),
                synapse("h_if", "output-0", 1.0),
            ],
        );
        // x = -1 → negative branch (3·-1 = -3); x = 1 → positive branch (2).
        let corpus = tiny_corpus(tmp.path(), &[(-1.0, -3.0), (1.0, 2.0)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let outcome = run_scan(&creature, tmp.path(), &corpus, &stats);
        let pred = outcome
            .prediction(&synapse_key("input-0", "h_if"))
            .expect("scanned");
        // Cutting the only condition edge empties the role: the IF flattens to
        // the negative branch (condition_sum 0 → not > 0), so every record
        // reads 3·x afterwards.
        assert_eq!(pred.model, ScanModel::Prune);
        assert_eq!(pred.growth_units_delta, -0.1);
        // Predicted Δerror: record -1 unchanged (negative branch was taken);
        // record 1 moves from 2 to 3, so Δmse = (3-2)² = 1 over 2 records.
        let expected = 0.5;
        assert!(
            (pred.delta_error - expected).abs() < 1e-7,
            "{} vs {expected}",
            pred.delta_error
        );
    }

    #[test]
    fn a_substitution_model_keeps_aggregate_arity() {
        let tmp = tempfile::tempdir().unwrap();
        // h (TANH, so no identity collapse) feeds a MINIMUM with two inward
        // edges: the prune would leave the MINIMUM uncompensated, so the razor
        // proposes the substitution — h becomes a constant emitting its mean
        // and the edge stays.
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h", 0.25, Some("TANH")),
                neuron("hidden", "h_min", 0.0, Some("MINIMUM")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h", 1.0),
                synapse("h", "h_min", 1.0),
                synapse("input-0", "h_min", 1.0),
                synapse("h_min", "output-0", 1.0),
            ],
        );
        let corpus = tiny_corpus(tmp.path(), &[(-2.0, -2.0), (1.0, 1.0)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let baseline = mean_error(&creature, tmp.path(), &corpus);
        let outcome = run_scan(&creature, tmp.path(), &corpus, &stats);
        let pred = outcome.prediction("h").expect("scanned");
        assert_eq!(pred.model, ScanModel::Substitute);
        // The miniature calibration check: the razor's own proposal for this
        // visit is the constant substitution, and its per-record error must
        // match the prediction.
        let proposed = crate::sweep::propose(
            &creature,
            &stats,
            crate::signature::MergeIndex::empty(),
            "h",
        )
        .expect("the razor proposes a substitution");
        assert_eq!(proposed.kind, crate::sweep::CandidateKind::Constant);
        let candidate_error = mean_error(&proposed.creature, tmp.path(), &corpus);
        let actual_delta = candidate_error - baseline;
        assert!(
            (pred.delta_error - actual_delta).abs() < 1e-7,
            "predicted {} vs applied {actual_delta}",
            pred.delta_error
        );
    }

    #[test]
    fn a_constant_source_folds_exactly_and_is_classified() {
        let tmp = tempfile::tempdir().unwrap();
        // `c` keeps a second outward edge (to the output), so cutting `c→h`
        // strands nothing and the cut stays predicted.
        let creature = creature(
            1,
            1,
            vec![
                neuron("constant", "c", 1.5, None),
                neuron("hidden", "h", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("c", "h", 2.0),
                synapse("c", "output-0", 0.5),
                synapse("input-0", "h", 1.0),
                synapse("h", "output-0", 1.0),
            ],
        );
        let corpus = tiny_corpus(tmp.path(), &[(-1.0, -1.0), (1.0, 1.0)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let outcome = run_scan(&creature, tmp.path(), &corpus, &stats);
        let pred = outcome.prediction(&synapse_key("c", "h")).expect("scanned");
        assert_eq!(pred.model, ScanModel::FoldableConstant);
        // The fold is exact: the prediction is f32 rounding noise.
        assert!(pred.delta_error.abs() < 1e-7, "{pred:?}");
        assert_eq!(pred.growth_units_delta, -0.1);
    }

    #[test]
    fn a_cut_that_strands_its_constant_source_is_predicted_with_cores_cascade() {
        let tmp = tempfile::tempdir().unwrap();
        // `c`'s only outward edge is c→h. Cutting it leaves the constant with
        // nothing to feed, so core's cleanup removes it: dead structure, so the
        // cut is predicted with core's own post-cut components.
        let creature = creature(
            1,
            1,
            vec![
                neuron("constant", "c", 1.5, None),
                neuron("hidden", "h", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("c", "h", 2.0),
                synapse("input-0", "h", 1.0),
                synapse("h", "output-0", 1.0),
            ],
        );
        let corpus = tiny_corpus(tmp.path(), &[(-1.0, -1.0), (1.0, 1.0)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let baseline = mean_error(&creature, tmp.path(), &corpus);
        let outcome = run_scan_at_growth(&creature, tmp.path(), &corpus, &stats);

        let stranding = synapse_key("c", "h");
        assert!(
            !outcome.unmodeled.contains(&stranding),
            "{:?}",
            outcome.unmodeled
        );
        assert!(
            !outcome.cascade_unmodeled.contains(&stranding),
            "{:?}",
            outcome.cascade_unmodeled
        );
        let pred = outcome
            .prediction(&stranding)
            .expect("the stranding cut is predicted");

        let proposed = crate::sweep::propose(
            &creature,
            &stats,
            crate::signature::MergeIndex::empty(),
            &stranding,
        )
        .expect("the razor proposes the prune");
        assert!(
            proposed.creature.neurons.iter().all(|n| n.uuid != "c"),
            "core removes the stranded constant"
        );
        let actual_delta = mean_error(&proposed.creature, tmp.path(), &corpus) - baseline;
        assert!(
            (pred.delta_error - actual_delta).abs() < 1e-7,
            "predicted {} vs applied {actual_delta}",
            pred.delta_error
        );
        // Δcomplexity is core's own figure for the applied candidate.
        let before = compute_score_components(&creature).unwrap();
        let after = compute_score_components(&proposed.creature).unwrap();
        let core_delta = complexity_penalty(&after, outcome.growth_cost)
            - complexity_penalty(&before, outcome.growth_cost);
        let predicted_delta = -pred.delta_score - pred.delta_error;
        assert!(
            (predicted_delta - core_delta).abs() < 1e-12,
            "predicted Δcomplexity {predicted_delta} vs core {core_delta}"
        );
    }

    #[test]
    fn a_cut_that_strands_its_target_is_predicted_with_cores_fold() {
        let tmp = tempfile::tempdir().unwrap();
        // h_t's only inward edge is input-0→h_t. Cutting it leaves h_t with
        // nothing to sum, so core folds it at tanh(0.5 + w·μ), the value the
        // propagator already gives it. Only the complexity changes, and the
        // scan takes it from core's build.
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_t", 0.5, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_t", 1.0),
                synapse("h_t", "output-0", 1.0),
                synapse("input-0", "output-0", 0.5),
            ],
        );
        let corpus = tiny_corpus(tmp.path(), &[(-1.0, 0.0), (1.0, 1.0), (0.25, 0.5)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let baseline = mean_error(&creature, tmp.path(), &corpus);
        let outcome = run_scan_at_growth(&creature, tmp.path(), &corpus, &stats);

        let stranding = synapse_key("input-0", "h_t");
        assert!(
            !outcome.unmodeled.contains(&stranding),
            "{:?}",
            outcome.unmodeled
        );
        assert!(
            outcome.cascade_unmodeled.is_empty(),
            "{:?}",
            outcome.cascade_unmodeled
        );
        let pred = outcome
            .prediction(&stranding)
            .expect("the target-stranding cut is predicted");

        let proposed = crate::sweep::propose(
            &creature,
            &stats,
            crate::signature::MergeIndex::empty(),
            &stranding,
        )
        .expect("the razor proposes the prune");
        // Core really folds h_t: it is no longer a hidden neuron.
        let detail = proposed.prune.as_ref().expect("a prune candidate");
        assert_eq!(detail.folded_neurons, vec!["h_t".to_string()]);
        assert!(
            proposed
                .creature
                .neurons
                .iter()
                .all(|n| n.uuid != "h_t" || n.neuron_type == "constant"),
            "h_t is folded away"
        );

        // Calibration: the predicted Δerror is the applied candidate's to f32
        // accumulation noise, well under 1e-7.
        let actual_delta = mean_error(&proposed.creature, tmp.path(), &corpus) - baseline;
        assert!(
            (pred.delta_error - actual_delta).abs() < 1e-7,
            "predicted {} vs applied {actual_delta}",
            pred.delta_error
        );
        // Δcomplexity is core's own figure for the applied candidate.
        let before = compute_score_components(&creature).unwrap();
        let after = compute_score_components(&proposed.creature).unwrap();
        let core_delta = complexity_penalty(&after, outcome.growth_cost)
            - complexity_penalty(&before, outcome.growth_cost);
        let predicted_delta = -pred.delta_score - pred.delta_error;
        assert!(
            (predicted_delta - core_delta).abs() < 1e-12,
            "predicted Δcomplexity {predicted_delta} vs core {core_delta}"
        );

        // The sibling cut strands nothing and stays predicted.
        let sibling = synapse_key("input-0", "output-0");
        assert!(outcome.prediction(&sibling).is_some());
    }

    #[test]
    fn a_duplicate_pair_into_an_if_matches_the_core_prune() {
        let tmp = tempfile::tempdir().unwrap();
        // input-0 feeds h_if twice, a condition edge and a positive edge, and
        // input-1 feeds it through a negative edge. The pair's visit must model
        // the row core's prune removes.
        let creature = creature(
            2,
            1,
            vec![
                neuron("hidden", "h_if", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                typed_synapse("input-0", "h_if", 1.0, "condition"),
                typed_synapse("input-0", "h_if", 2.0, "positive"),
                typed_synapse("input-1", "h_if", 3.0, "negative"),
                synapse("h_if", "output-0", 1.0),
            ],
        );
        let corpus = two_input_corpus(
            tmp.path(),
            &[(1.0, 0.5, 0.2), (-1.0, 0.5, 0.9), (2.0, -0.5, 0.4)],
        );
        let stats = measure(&creature, tmp.path(), &corpus);
        let baseline = mean_error(&creature, tmp.path(), &corpus);
        let outcome = run_scan(&creature, tmp.path(), &corpus, &stats);

        let key = synapse_key("input-0", "h_if");
        let pred = outcome.prediction(&key).expect("the pair is scanned");
        let proposed = crate::sweep::propose(
            &creature,
            &stats,
            crate::signature::MergeIndex::empty(),
            &key,
        )
        .expect("the razor proposes the prune");
        let actual_delta = mean_error(&proposed.creature, tmp.path(), &corpus) - baseline;
        assert!(
            (pred.delta_error - actual_delta).abs() < 1e-7,
            "predicted {} vs applied {actual_delta}",
            pred.delta_error
        );
    }

    #[test]
    fn a_neuron_ablation_with_a_moved_target_downstream_matches_the_applied_candidate() {
        let tmp = tempfile::tempdir().unwrap();
        // N feeds A and B, A feeds B, and B feeds the output. Ablating N moves
        // A and B; B's own N term and fold must survive A's change.
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "n", 0.3, Some("TANH")),
                neuron("hidden", "a", -0.2, Some("TANH")),
                neuron("hidden", "b", 0.1, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "n", 1.5),
                synapse("input-0", "a", -0.8),
                synapse("n", "a", 0.7),
                synapse("n", "b", 1.2),
                synapse("a", "b", 0.9),
                synapse("b", "output-0", 1.1),
            ],
        );
        let corpus = tiny_corpus(
            tmp.path(),
            &[(-1.0, 0.3), (0.5, -0.4), (2.0, 1.1), (-0.25, 0.0)],
        );
        let stats = measure(&creature, tmp.path(), &corpus);
        let baseline = mean_error(&creature, tmp.path(), &corpus);
        let outcome = run_scan(&creature, tmp.path(), &corpus, &stats);
        let pred = outcome.prediction("n").expect("scanned");
        let proposed = crate::sweep::propose(
            &creature,
            &stats,
            crate::signature::MergeIndex::empty(),
            "n",
        )
        .expect("the razor proposes the ablation");
        assert_eq!(proposed.kind, crate::sweep::CandidateKind::Ablation);
        let actual_delta = mean_error(&proposed.creature, tmp.path(), &corpus) - baseline;
        assert!(
            (pred.delta_error - actual_delta).abs() < 1e-9,
            "predicted {} vs applied {actual_delta}",
            pred.delta_error
        );
    }

    #[test]
    fn a_minimum_output_fed_by_two_moved_inputs_counts_each_record_once() {
        let tmp = tempfile::tempdir().unwrap();
        // N feeds A and B, and both feed a MINIMUM output (fan-in 2). Ablating
        // N moves both of the output's inputs on the same record.
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "n", 0.3, Some("TANH")),
                neuron("hidden", "a", -0.2, Some("TANH")),
                neuron("hidden", "b", 0.4, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("MINIMUM")),
            ],
            vec![
                synapse("input-0", "n", 1.5),
                synapse("input-0", "a", -0.8),
                synapse("input-0", "b", 0.6),
                synapse("n", "a", 0.7),
                synapse("n", "b", -1.2),
                synapse("a", "output-0", 1.0),
                synapse("b", "output-0", 1.0),
            ],
        );
        let corpus = tiny_corpus(
            tmp.path(),
            &[(-1.0, 0.3), (0.5, -0.4), (2.0, 1.1), (-0.25, 0.0)],
        );
        let stats = measure(&creature, tmp.path(), &corpus);
        let baseline = mean_error(&creature, tmp.path(), &corpus);
        let outcome = run_scan(&creature, tmp.path(), &corpus, &stats);
        let pred = outcome.prediction("n").expect("scanned");
        let proposed = crate::sweep::propose(
            &creature,
            &stats,
            crate::signature::MergeIndex::empty(),
            "n",
        )
        .expect("the razor proposes the ablation");
        assert_eq!(proposed.kind, crate::sweep::CandidateKind::Ablation);
        let actual_delta = mean_error(&proposed.creature, tmp.path(), &corpus) - baseline;
        assert!(
            (pred.delta_error - actual_delta).abs() < 1e-9,
            "predicted {} vs applied {actual_delta}",
            pred.delta_error
        );
    }

    #[test]
    fn a_synapse_cut_predicts_the_core_complexity_change() {
        let tmp = tempfile::tempdir().unwrap();
        // The cut folds w·μ into h's bias; input-1 keeps h alive, so nothing
        // cascades and the applied candidate is the direct structural change.
        let creature = creature(
            2,
            1,
            vec![
                neuron("hidden", "h", 0.5, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h", 2.0),
                synapse("input-1", "h", 0.5),
                synapse("h", "output-0", 1.0),
            ],
        );
        let corpus = two_input_corpus(
            tmp.path(),
            &[(1.0, 0.5, 0.2), (3.0, -0.5, 0.9), (2.0, 0.0, 0.4)],
        );
        let stats = measure(&creature, tmp.path(), &corpus);
        // A growth cost of 0.01 makes the complexity change large enough to
        // compare at 1e-12.
        let growth = 0.01;
        let before = compute_score_components(&creature).unwrap();
        let baseline_penalty = complexity_penalty(&before, growth);
        let outcome = scan_feasibility(
            &ManualClock::new(),
            &creature,
            "test-checksum",
            &stats,
            MergeIndex::empty(),
            tmp.path(),
            &corpus,
            0.1,
            baseline_penalty,
            Some("MSE"),
            8,
            &[],
            &CancelToken::new(),
            None,
        )
        .unwrap();
        let key = synapse_key("input-0", "h");
        let pred = outcome.prediction(&key).expect("scanned");
        let proposed = crate::sweep::propose(
            &creature,
            &stats,
            crate::signature::MergeIndex::empty(),
            &key,
        )
        .expect("the razor proposes the prune");
        let after = compute_score_components(&proposed.creature).unwrap();
        assert_ne!(
            proposed.creature.neurons[0].bias, creature.neurons[0].bias,
            "the cut must fold into h's bias for this test to mean anything"
        );
        let core_delta = complexity_penalty(&after, growth) - complexity_penalty(&before, growth);
        // delta_score = -delta_error - Δcomplexity, so Δcomplexity is recovered
        // from the prediction without restating the formula.
        let predicted_delta = -pred.delta_score - pred.delta_error;
        assert!(
            (predicted_delta - core_delta).abs() < 1e-12,
            "predicted Δcomplexity {predicted_delta} vs core {core_delta}"
        );
    }

    #[test]
    fn predictions_rank_best_first() {
        let outcome = ScanOutcome {
            format_version: SCAN_FORMAT_VERSION,
            incumbent_checksum: "c".into(),
            corpus_identity: "corpus".into(),
            stats_tag: "full".into(),
            record_count: 1,
            baseline_error: 0.1,
            scored_baseline_error: 0.1,
            growth_cost: 1e-7,
            cost_name: Some("MSE".into()),
            baseline_complexity_penalty: 1e-7,
            predictions: vec![
                Prediction {
                    uuid: "low".into(),
                    visit: "neuron".into(),
                    model: ScanModel::Prune,
                    delta_error: 0.0,
                    delta_score: 1e-8,
                    growth_units_delta: -1.0,
                    records_touched: 0,
                },
                Prediction {
                    uuid: "high".into(),
                    visit: "synapse".into(),
                    model: ScanModel::Prune,
                    delta_error: -1e-6,
                    delta_score: 1e-6,
                    growth_units_delta: -0.1,
                    records_touched: 2,
                },
            ],
            unmodeled: vec![],
            cascade_unmodeled: vec![],
            back_test: BackTest::default(),
            ms: 0,
        };
        let mut index = ScanIndex::of(&outcome);
        assert_eq!(
            index.next_proposal(0.0, &HashSet::new()).as_deref(),
            Some("high")
        );
        assert_eq!(
            index.next_proposal(0.0, &HashSet::new()).as_deref(),
            Some("high")
        );
        index.mark_proposed("high");
        assert_eq!(
            index.next_proposal(0.0, &HashSet::new()).as_deref(),
            Some("low")
        );
        // Below the threshold nothing is proposed.
        index.mark_proposed("low");
        assert!(index.exhausted(0.0));
        assert!(index.next_proposal(1.0, &HashSet::new()).is_none());
        assert_eq!(outcome.predictions.len(), 2);
        assert!(outcome.baseline_error() > 0.0);
    }

    #[test]
    fn cache_round_trip_and_key_mismatch() {
        let tmp = tempfile::tempdir().unwrap();
        let outcome = ScanOutcome {
            format_version: SCAN_FORMAT_VERSION,
            incumbent_checksum: "c".into(),
            corpus_identity: "corpus".into(),
            stats_tag: "full".into(),
            record_count: 1,
            baseline_error: 0.1,
            scored_baseline_error: 0.1,
            growth_cost: 1e-7,
            cost_name: Some("RMSE".into()),
            baseline_complexity_penalty: 0.25,
            predictions: vec![Prediction {
                uuid: "h".into(),
                visit: "neuron".into(),
                model: ScanModel::Prune,
                delta_error: 0.0,
                delta_score: 1e-7,
                growth_units_delta: -1.0,
                records_touched: 0,
            }],
            unmodeled: vec![],
            cascade_unmodeled: vec![],
            back_test: BackTest::default(),
            ms: 12,
        };
        let path = cache_path(tmp.path(), "c", "corpus", "full");
        store_cached_scan(&path, &outcome).unwrap();
        let load = |checksum: &str, stats: &str, cost: Option<&str>, bcp: f64| {
            load_cached_scan(&path, checksum, "corpus", stats, cost, bcp).unwrap()
        };
        let loaded = load("c", "full", Some("RMSE"), 0.25).expect("a full match loads");
        assert_eq!(loaded.ms, 0);
        assert_eq!(loaded.predictions, outcome.predictions);
        assert!(load("other", "full", Some("RMSE"), 0.25).is_none());
        assert!(load("c", "sampled", Some("RMSE"), 0.25).is_none());
        // A different scorer cost or baseline complexity penalty changes every
        // prediction, so the cache is refused rather than reused.
        assert!(load("c", "full", Some("MSE"), 0.25).is_none());
        assert!(load("c", "full", None, 0.25).is_none());
        assert!(load("c", "full", Some("RMSE"), 0.2500001).is_none());
        // A v1 cache (before the propagator and the complexity model changed)
        // is never read, whatever its keys say.
        let mut stale = outcome.clone();
        stale.format_version = 1;
        store_cached_scan(&path, &stale).unwrap();
        assert!(load("c", "full", Some("RMSE"), 0.25).is_none());
        // A v3 cache routes a source-stranding cut as unmodeled, so it is
        // refused too.
        let mut v3 = outcome.clone();
        v3.format_version = 3;
        store_cached_scan(&path, &v3).unwrap();
        assert!(load("c", "full", Some("RMSE"), 0.25).is_none());
    }
}
