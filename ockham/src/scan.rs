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
//!    `MAXIMUM` recompute over their inputs. The cone stops as soon as a
//!    change is exactly `0.0`.
//! 5. **Score it.** The per-record error change accumulates in f64 and the
//!    predicted Δscore combines it with the cut's complexity change under
//!    [`neat_core::score`], using the growth cost inferred from the run's own
//!    authoritative baseline — the formula is never copied.
//!
//! Unsupported structure — a squash other than the ordinary ones or
//! `MINIMUM` / `MAXIMUM` / `IF`, a recurrent (non-forward-only) creature, a
//! cost function other than `MSE` / `RMSE` — fails the scan with a clear
//! error rather than substituting an estimate.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;

use neat_core::loss::mse_record;
use neat_core::range::apply_limit_range;
use neat_core::score::{complexity_penalty, compute_score_components};
use neat_core::squash::{SquashType, apply_squash};
use neat_core::synapse_type::SynapseType;
use neat_core::{CreatureExport, TrainingDataConfig, compile_creature, parse_squash_name};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cancel::CancelToken;
use crate::clock::Clock;
use crate::collapse::{CollapseOptions, collapse_identity};
use crate::corpus::{CorpusInfo, for_each_chunk};
use crate::signature::MergeIndex;
use crate::stats::{ActivationStats, source_value};
use crate::sweep::{edge_visits, is_bare_deletion_key, is_identity, parse_synapse_key};

/// Records held in one activation-cache block (Issue #321).
///
/// A block of this many records × the production creature's 10,610 neurons ×
/// 4 bytes is about 350 MB; halve it on a small host.
pub const DEFAULT_SCAN_BLOCK_RECORDS: usize = 8_192;

/// Scan-cache format version, bumped when the prediction schema changes.
pub const SCAN_FORMAT_VERSION: u32 = 1;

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
    /// exactly (`HYPOT`, `HYPOTv2`, `MEAN`).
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
    /// The incumbent cannot be compiled.
    Compile(String),
    /// The growth cost cannot be inferred from the authoritative baseline.
    GrowthCost(String),
    /// Corpus streaming failed.
    Corpus(String),
    /// The run was cancelled mid-scan.
    Cancelled,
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
            ScanError::Compile(m) => write!(f, "cannot compile the incumbent: {m}"),
            ScanError::GrowthCost(m) => write!(f, "cannot infer the scorer's growth cost: {m}"),
            ScanError::Corpus(m) => write!(f, "corpus scan failed: {m}"),
            ScanError::Cancelled => write!(f, "scan cancelled"),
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
    /// Direct structural Δ in scorer growth units (`hidden + synapses / 10`),
    /// negative when the cut removes structure. The cleanup cascade is not
    /// modelled, so the exact figure comes from the scored candidate.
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
    /// Baseline error the scan's own forward pass measured (MSE mean).
    pub baseline_error: f64,
    /// Authoritative baseline error the scorer reported, for the gap check.
    pub scored_baseline_error: f64,
    /// Growth cost inferred from the authoritative baseline.
    pub growth_cost: f64,
    /// Predictions, best (highest predicted Δscore) first.
    pub predictions: Vec<Prediction>,
    /// Visits the scan could not model; they stay on the sweep path.
    pub unmodeled: Vec<String>,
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

    /// The scan's own measured baseline error (MSE mean).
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

/// Load a scan cache file only when every key matches.
pub fn load_cached_scan(
    path: &Path,
    checksum: &str,
    corpus_identity: &str,
    stats_tag: &str,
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
    /// Role at the target.
    synapse_type: SynapseType,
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
            // aggregates the creatures carry (IF, MINIMUM, MAXIMUM, MEAN);
            // every other aggregate (the deprecated HYPOT pair, or a future
            // core addition) is refused, never estimated.
            if squash_type.is_aggregate()
                && !matches!(
                    squash_type,
                    SquashType::Minimum | SquashType::Maximum | SquashType::If | SquashType::Mean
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

        let mut edges = Vec::with_capacity(synapses.len());
        let mut outgoing: Vec<Vec<u32>> = vec![Vec::new(); num_neurons];
        let mut pair_row: HashMap<(String, String), u32> = HashMap::new();
        for (k, row) in synapses.iter().enumerate() {
            let from = row.from_index as u32;
            let to = row_target[k] as u32;
            let key = (uuid[from as usize].clone(), uuid[to as usize].clone());
            let weight = row.weight;
            let synapse_type = SynapseType::from(row.synapse_type);
            edges.push(EdgeRow {
                from,
                to,
                weight,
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
        // MINIMUM/MAXIMUM left with nothing read their bias alone, so the fold
        // stands in exactly. HYPOT*/MEAN never reach here: the view refuses
        // them.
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
    /// Direct structural Δ in growth units (negative = removes structure).
    growth_units_delta: f64,
    /// Direct squash-penalty Δ (negative when an IF flattens).
    squash_penalty_delta: f64,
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
    num_outputs: usize,
    row: usize,
    /// Changed neurons and their new activations, in this record's cone.
    overrides: Vec<(u32, f32)>,
    /// Changed neurons not yet recomputed, smallest index first.
    queue: BinaryHeap<Reverse<u32>>,
}

impl<'a> Propagator<'a> {
    fn new(view: &'a CompiledView, cache: &'a [f32], num_neurons: usize) -> Self {
        Self {
            view,
            cache,
            num_neurons,
            num_outputs: view.num_outputs,
            row: 0,
            overrides: Vec::with_capacity(16),
            queue: BinaryHeap::new(),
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
            SquashType::Mean => {
                let mut sum = 0.0f32;
                let mut n = 0usize;
                for k in start..end {
                    if let Some(val) = edge_val(k) {
                        sum += val;
                        n += 1;
                    }
                }
                let activation = if n == 0 { bias } else { sum / n as f32 + bias };
                apply_limit_range(squash, activation)
            }
            SquashType::If => {
                let mut condition_sum = 0.0f32;
                let mut positive_sum = 0.0f32;
                let mut negative_sum = 0.0f32;
                for k in start..end {
                    let Some(val) = edge_val(k) else { continue };
                    match self.view.edges[k].synapse_type {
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

    /// Run one cut over the current record; returns the per-record Δerror
    /// (already divided by the output count) and whether an output moved.
    fn propagate_record(&mut self, cut: &CutModel, targets: &[f32]) -> (f64, bool) {
        self.overrides.clear();
        self.queue.clear();
        for (j, m) in &cut.targets {
            let new_act = self.recompute(*j, m);
            if new_act != self.cached(*j) {
                self.overrides.push((*j, new_act));
                self.queue.push(Reverse(*j));
            }
        }
        let mut delta_error = 0.0f64;
        let mut touched = false;
        let out_start = (self.num_neurons - self.num_outputs) as u32;
        while let Some(Reverse(j)) = self.queue.pop() {
            // The newest activation for j (recomputed once per queue entry).
            let Some(&(_, new_act)) = self.overrides.iter().rev().find(|(idx, _)| *idx == j) else {
                continue;
            };
            let old_act = self.cached(j);
            if new_act == old_act {
                continue;
            }
            // A changed output moves the per-record error.
            if self.view.is_output[j as usize] {
                let out = (j - out_start) as usize;
                let t = targets[out] as f64;
                let old = old_act as f64;
                let new = new_act as f64;
                delta_error +=
                    ((new - t) * (new - t) - (old - t) * (old - t)) / self.num_outputs as f64;
                touched = true;
            }
            // Push the downstream cone.
            for &edge in &self.view.outgoing[j as usize] {
                let to = self.view.edges[edge as usize].to;
                let new_down = self.recompute(to, &TargetMod::default());
                if new_down != self.cached(to) {
                    self.overrides.push((to, new_down));
                    self.queue.push(Reverse(to));
                }
            }
        }
        (delta_error, touched)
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

/// Build every cut model for the incumbent (Issue #321).
///
/// The dispatch mirrors [`crate::sweep::propose`]'s ladder — identity
/// collapse, then merge, then the core prune with constant substitution as the
/// preferred shape when the prune leaves a target uncompensated — so the model
/// predicts the transform the sweep will actually propose.
fn build_cuts(
    creature: &CreatureExport,
    view: &CompiledView,
    stats: &ActivationStats,
    merges: &MergeIndex,
) -> (Vec<CutModel>, Vec<String>) {
    let mut cuts = Vec::new();
    let mut unmodeled = Vec::new();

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
                m.bias_delta = edge.weight as f64 * mean;
                if view.is_fixed(edge.from) {
                    model = ScanModel::FoldableConstant;
                }
            }
        }
        // An IF whose last condition edge went flattens to the always-taken
        // branch; the direct proxy charges the squash penalty for it.
        let squash_delta = if edge.synapse_type == SynapseType::Condition {
            let incoming = view.incoming_rows(j);
            let other_condition = incoming
                .iter()
                .filter(|k| **k != row)
                .any(|k| view.edges[*k as usize].synapse_type == SynapseType::Condition);
            if other_condition { 0.0 } else { -3.0 }
        } else {
            0.0
        };
        cuts.push(CutModel {
            uuid: key,
            visit: "synapse",
            model,
            growth_units_delta: -0.1,
            squash_penalty_delta: squash_delta,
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
            cuts.push(CutModel {
                uuid: uuid.clone(),
                visit: "neuron",
                model: ScanModel::IdentityCollapse,
                growth_units_delta: collapse.after.growth_units - collapse.before.growth_units,
                squash_penalty_delta: 0.0,
                targets: Vec::new(),
                inert: true,
            });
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

        let mut squash_delta = 0.0;
        let mut targets = Vec::with_capacity(by_target.len());
        for (j, rows) in by_target {
            if substitute {
                // The substitution keeps every edge; the source now emits its
                // mean, so each row's contribution is the constant `(w·μ)`.
                let constant = mean.expect("substitute implies a mean");
                targets.push((
                    j,
                    TargetMod {
                        replaced: rows
                            .iter()
                            .map(|k| {
                                let w = view.edges[*k as usize].weight;
                                (*k, (w as f64 * constant) as f32)
                            })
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
                        .map(|k| view.edges[*k as usize].weight as f64 * mean)
                        .sum();
                }
                targets.push((j, m));
            }
            // An IF whose last condition edge went flattens.
            let incoming = view.incoming_rows(j);
            let remaining_condition = incoming
                .iter()
                .filter(|k| !rows.contains(k))
                .any(|k| view.edges[*k as usize].synapse_type == SynapseType::Condition);
            let had_condition = rows
                .iter()
                .any(|k| view.edges[*k as usize].synapse_type == SynapseType::Condition);
            if had_condition && !remaining_condition {
                squash_delta -= 3.0;
            }
        }
        // Removing the neuron drops the neuron and every incident edge.
        let growth_delta =
            -1.0 - (outgoing.len() as f64 + view.incoming_rows(n_idx).len() as f64) / 10.0;
        cuts.push(CutModel {
            uuid: uuid.clone(),
            visit: "neuron",
            model: if substitute {
                ScanModel::Substitute
            } else {
                ScanModel::Prune
            },
            growth_units_delta: growth_delta,
            squash_penalty_delta: squash_delta,
            targets,
            inert: false,
        });
    }

    (cuts, unmodeled)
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
fn run_pass(
    creature: &CreatureExport,
    view: &CompiledView,
    cuts: &[CutModel],
    training_dir: &Path,
    corpus: &CorpusInfo,
    block_records: usize,
    cancel: &CancelToken,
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
) -> Result<ScanOutcome, ScanError> {
    let started = clock.now();
    match cost_name {
        None | Some("MSE") | Some("RMSE") => {}
        Some(other) => return Err(ScanError::UnsupportedCost(other.to_string())),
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
    let (cuts, unmodeled) = build_cuts(incumbent, &view, stats, merges);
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
        let cp_proxy_delta =
            growth_cost * (cut.growth_units_delta + cut.squash_penalty_delta / 100.0);
        let delta_score = -delta_error - cp_proxy_delta;
        predictions.push(Prediction {
            uuid: cut.uuid.clone(),
            visit: cut.visit.to_string(),
            model: cut.model,
            delta_error,
            delta_score,
            growth_units_delta: cut.growth_units_delta,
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
        baseline_error: baseline_mse,
        scored_baseline_error: baseline_error,
        growth_cost,
        predictions,
        unmodeled,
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

    #[test]
    fn an_unknown_aggregate_fails_loudly() {
        // HYPOT is deprecated and the name parser refuses it outright; the
        // UnsupportedSquash arm guards any future aggregate the parser does
        // accept but the propagator does not implement — the run fails with a
        // clear error either way, never an estimate.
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
    fn a_mean_target_drop_matches_the_core_prune() {
        let tmp = tempfile::tempdir().unwrap();
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_src", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_mean", 0.0, Some("MEAN")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_src", 1.0),
                synapse("h_src", "h_mean", 1.0),
                synapse("input-0", "h_mean", 2.0),
                synapse("h_mean", "output-0", 1.0),
            ],
        );
        let corpus = tiny_corpus(tmp.path(), &[(-1.0, 0.0), (1.0, 2.0)]);
        let stats = measure(&creature, tmp.path(), &corpus);
        let baseline = mean_error(&creature, tmp.path(), &corpus);
        let outcome = run_scan(&creature, tmp.path(), &corpus, &stats);
        let pred = outcome
            .prediction(&synapse_key("h_src", "h_mean"))
            .expect("scanned");
        assert_eq!(pred.model, ScanModel::Prune);
        // The applied prune drops the term at the MEAN (an aggregate with an
        // edge left); the prediction must match that creature per record.
        let built = crate::prune::prune_edge(
            &creature,
            "h_src",
            "h_mean",
            stats.by_uuid("h_src").map(|s| s.mean),
            stats.by_uuid("h_src"),
        )
        .expect("the prune builds");
        let candidate_error = mean_error(&built.creature, tmp.path(), &corpus);
        let actual_delta = candidate_error - baseline;
        assert!(
            (pred.delta_error - actual_delta).abs() < 1e-5,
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
        )
        .unwrap_err();
        assert!(matches!(err, ScanError::UnsupportedCost(_)), "{err}");
        assert!(err.to_string().contains("MAE"), "{err}");
    }

    #[test]
    fn a_prune_model_matches_the_core_prune_per_record() {
        let tmp = tempfile::tempdir().unwrap();
        let creature = identity_fixture();
        let corpus = tiny_corpus(tmp.path(), &[(-1.0, 0.0), (0.0, 0.5), (1.0, 1.0)]);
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
            (pred.delta_error - actual_delta).abs() < 1e-5,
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
            (pred.delta_error - expected).abs() < 1e-6,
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
            (pred.delta_error - actual_delta).abs() < 1e-5,
            "predicted {} vs applied {actual_delta}",
            pred.delta_error
        );
    }

    #[test]
    fn a_constant_source_folds_exactly_and_is_classified() {
        let tmp = tempfile::tempdir().unwrap();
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
        let outcome = run_scan(&creature, tmp.path(), &corpus, &stats);
        let pred = outcome.prediction(&synapse_key("c", "h")).expect("scanned");
        assert_eq!(pred.model, ScanModel::FoldableConstant);
        // The fold is exact: the prediction is f32 rounding noise.
        assert!(pred.delta_error.abs() < 1e-5, "{pred:?}");
        assert_eq!(pred.growth_units_delta, -0.1);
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
            back_test: BackTest::default(),
            ms: 12,
        };
        let path = cache_path(tmp.path(), "c", "corpus", "full");
        store_cached_scan(&path, &outcome).unwrap();
        let loaded = load_cached_scan(&path, "c", "corpus", "full")
            .unwrap()
            .unwrap();
        assert_eq!(loaded.ms, 0);
        assert_eq!(loaded.predictions, outcome.predictions);
        assert!(
            load_cached_scan(&path, "other", "corpus", "full")
                .unwrap()
                .is_none()
        );
        assert!(
            load_cached_scan(&path, "c", "corpus", "sampled")
                .unwrap()
                .is_none()
        );
    }
}
