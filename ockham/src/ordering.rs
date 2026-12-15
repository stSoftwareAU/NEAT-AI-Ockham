//! Named, reproducible candidate ordering strategies (Issue #11).
//!
//! An ordering only decides **which hidden neuron is tested sooner**. It never
//! declares a neuron safe to remove: every candidate still passes
//! `creature.validate()`, the sampled screen and full authoritative scoring
//! exactly as it does under the random control.
//!
//! Every strategy starts from the seeded random permutation and then applies a
//! **stable** sort by its ranking key, so ties keep an unbiased random order
//! and the whole visitation order is reproducible from
//! `(seed, ordering, random quota)`.
//!
//! [`Ordering::Random`] is the control and remains the default. A strategy is
//! only promoted to the default when benchmark evidence shows better
//! scorer-verified improvement economics.

use std::collections::{HashMap, HashSet};
use std::fmt;

use neat_core::{
    CreatureExport, NeuronExport, SquashType, SynapseExport, SynapseType, parse_squash_name,
    parse_synapse_type,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ablation::growth_units;
use crate::cascade::{CascadeEstimate, CascadeIndex};
use crate::features::CandidateFeatures;
use crate::priority::PriorityContext;
use crate::sensitivity::SensitivityIndex;
use crate::stats::{ActivationStats, SourceRanges};

/// Ranking strategy for the pruning sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Ordering {
    /// Seeded random without replacement — the control, and the default.
    #[default]
    Random,
    /// Lowest activation variance (nearly constant neurons) first.
    LowVariance,
    /// Lowest mean absolute activation (quietest neurons) first.
    LowMeanAbs,
    /// Smallest activation range (`max - min`) first.
    NarrowRange,
    /// Smallest `mean_abs_activation × Σ|outgoing weight|` first.
    LowOutgoingContribution,
    /// Fewest outgoing synapses (smallest structural blast radius) first.
    LowFanOut,
    /// Largest growth-unit saving per removed structure first.
    HighGrowthSaving,
    /// `IDENTITY` neurons (exact-fold opportunities) first.
    IdentityFirst,
    /// Largest cascade-aware growth-unit saving first (Issue #106).
    ///
    /// Unlike [`Ordering::HighGrowthSaving`], which counts only the neuron and
    /// the synapses touching it, this counts the structure recursive cleanup
    /// would strand behind the cut as well.
    CascadeSaving,
    /// Least estimated behavioural damage per cascade growth unit first (#106).
    ///
    /// `mean_abs_activation × Σ abs(outgoing weight)` — the downstream
    /// sensitivity [`Ordering::LowOutgoingContribution`] ranks by — divided by
    /// the cascade saving, so a quiet neuron that takes a lot of structure with
    /// it is tried before a loud one that takes little.
    CascadeRiskRatio,
    /// Least downstream output sensitivity first (Issue #105).
    ///
    /// The [`crate::sensitivity`] importance propagated backwards from the
    /// outputs, so a neuron whose whole downstream path is attenuated is tried
    /// before one the outputs still depend on — however loud either is.
    LowOutputSensitivity,
    /// Least `mean_abs_activation × output importance` first (Issue #105).
    ///
    /// The estimated effect of the neuron on the final outputs: how loud it is,
    /// scaled by how much the topology behind it survives to the outputs.
    /// [`Ordering::LowOutgoingContribution`] is its one-layer special case —
    /// this one keeps multiplying all the way to the score.
    LowEstimatedEffect,
    /// Highest hand-built expected pruning value first (Issue #107).
    ///
    /// Every signal above read together — quietness, downstream sensitivity,
    /// fan-in, fan-out, range, squash, depth, cascade saving and what earlier
    /// epochs learnt — combined by [`crate::priority`] into
    /// `P(scorer confirms) × ln(1 + expected saving) ÷ expected cost`.
    Composite,
    /// [`Ordering::Composite`] with `P` from a fitted model (Issue #107).
    ///
    /// Requires `--ordering-model`; the model only ranks, and every candidate
    /// it promotes still faces the sampled screen and the full-corpus scorer.
    Learned,
}

impl Ordering {
    /// Every strategy, in documentation order.
    pub const ALL: &'static [Ordering] = &[
        Ordering::Random,
        Ordering::LowVariance,
        Ordering::LowMeanAbs,
        Ordering::NarrowRange,
        Ordering::LowOutgoingContribution,
        Ordering::LowFanOut,
        Ordering::HighGrowthSaving,
        Ordering::IdentityFirst,
        Ordering::CascadeSaving,
        Ordering::CascadeRiskRatio,
        Ordering::LowOutputSensitivity,
        Ordering::LowEstimatedEffect,
        Ordering::Composite,
        Ordering::Learned,
    ];

    /// Kebab-case name used on the CLI and in the journal.
    pub fn name(self) -> &'static str {
        match self {
            Ordering::Random => "random",
            Ordering::LowVariance => "low-variance",
            Ordering::LowMeanAbs => "low-mean-abs",
            Ordering::NarrowRange => "narrow-range",
            Ordering::LowOutgoingContribution => "low-outgoing-contribution",
            Ordering::LowFanOut => "low-fan-out",
            Ordering::HighGrowthSaving => "high-growth-saving",
            Ordering::IdentityFirst => "identity-first",
            Ordering::CascadeSaving => "cascade-saving",
            Ordering::CascadeRiskRatio => "cascade-risk-ratio",
            Ordering::LowOutputSensitivity => "low-output-sensitivity",
            Ordering::LowEstimatedEffect => "low-estimated-effect",
            Ordering::Composite => "composite",
            Ordering::Learned => "learned",
        }
    }

    /// Whether the strategy ranks by a cascade dry-run (Issue #106).
    ///
    /// The estimates cost one index of the creature, so they are built only for
    /// the strategies that read them.
    fn needs_cascade(self) -> bool {
        matches!(self, Ordering::CascadeSaving | Ordering::CascadeRiskRatio)
    }

    /// Whether the strategy ranks by a full feature vector (Issue #107).
    ///
    /// Extraction indexes the creature once — the same cost the cascade
    /// strategies pay — so it is done only for the strategies that read it.
    fn needs_features(self) -> bool {
        matches!(self, Ordering::Composite | Ordering::Learned)
    }

    /// Whether the strategy ranks by downstream output sensitivity (#105).
    ///
    /// The backward propagation costs one index of the creature, so it is built
    /// only for the strategies that read it.
    fn needs_sensitivity(self) -> bool {
        matches!(
            self,
            Ordering::LowOutputSensitivity | Ordering::LowEstimatedEffect
        )
    }

    /// Comma-separated list of every accepted name.
    pub fn names() -> String {
        Self::ALL
            .iter()
            .map(|o| o.name())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Parse a kebab-case name; unknown names name the valid set.
    pub fn parse(name: &str) -> Result<Self, String> {
        Self::ALL
            .iter()
            .copied()
            .find(|o| o.name() == name)
            .ok_or_else(|| {
                format!(
                    "unknown ordering `{name}`; expected one of: {}",
                    Self::names()
                )
            })
    }
}

impl fmt::Display for Ordering {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for Ordering {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Strategy plus the fraction of slots reserved for random exploration.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OrderingConfig<'a> {
    /// Ranking strategy.
    pub strategy: Ordering,
    /// Fraction of visitation slots drawn from the random control, in `[0, 1)`.
    pub random_quota: f64,
    /// Feature weights, fleet history and the learned model (Issue #107).
    ///
    /// `None` is the state of every strategy that ranks on one signal, and of a
    /// composite run with no learnings cache: the composite weights have
    /// defaults and the historical terms are simply zero. A `learned` run
    /// without one is a configuration fault [`Self::validate`] refuses.
    pub priority: Option<&'a PriorityContext>,
}

impl<'a> OrderingConfig<'a> {
    /// Config for `strategy` with no reserved random quota and no context.
    pub fn new(strategy: Ordering) -> Self {
        Self {
            strategy,
            random_quota: 0.0,
            priority: None,
        }
    }

    /// The same config reading `priority` (Issue #107).
    pub fn with_priority(self, priority: &'a PriorityContext) -> Self {
        Self {
            priority: Some(priority),
            ..self
        }
    }

    /// Reject a quota outside `[0, 1)`; the message names the flag.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.random_quota.is_finite() && (0.0..1.0).contains(&self.random_quota)) {
            return Err("--ordering-random-quota must be in [0, 1)".into());
        }
        Ok(())
    }

    /// The strategy that will actually rank the sweep (Issue #107).
    ///
    /// [`Ordering::Learned`] with no model loaded ranks by
    /// [`Ordering::Composite`], and says so: the sweep identity, the journal,
    /// the report and the candidate log all record the strategy that did the
    /// ranking, so composite output is never filed under the learned name. The
    /// configuration itself is refused before a run starts —
    /// [`Self::validate_ranker`] and `OckhamConfig::validate` — so this is what
    /// a library caller that skipped both gets, not a run's normal path.
    pub fn effective_strategy(&self) -> Ordering {
        match self.strategy {
            Ordering::Learned if !self.priority.is_some_and(|p| p.model.is_some()) => {
                Ordering::Composite
            }
            other => other,
        }
    }

    /// Refuse a `learned` ranking with no model attached (Issue #107).
    ///
    /// Checked once the run has loaded the model, because a model is a file
    /// rather than a flag value: a run that asked to be ranked by one must stop
    /// when it is missing rather than quietly ranking by something else.
    pub fn validate_ranker(&self) -> Result<(), String> {
        if self.strategy == Ordering::Learned && !self.priority.is_some_and(|p| p.model.is_some()) {
            return Err(
                "--ordering learned requires a fitted model; pass --ordering-model <model.json> \
                 (build one with `neat_ai_ockham train-ordering`)"
                    .into(),
            );
        }
        Ok(())
    }
}

/// SplitMix64 — enough for a reproducible Fisher–Yates shuffle.
pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = (self.next() as usize) % (i + 1);
            items.swap(i, j);
        }
    }
}

/// The exploration rank of one visit (Issue #316).
///
/// A domain-separated SHA-256 over `seed` and the visit's own key, first eight
/// digest bytes big-endian. It depends only on the seed and that key, so it
/// ignores enumeration order and every other visit: adding or removing a
/// candidate never moves the relative order of the survivors.
pub fn explore_key(seed: u64, visit: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"neat-ai-ockham/explore-key/v1\0");
    hasher.update(seed.to_le_bytes());
    hasher.update(visit.as_bytes());
    let digest = hasher.finalize();
    let mut head = [0u8; 8];
    head.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(head)
}

/// The default sweep seed when `--seed` is absent (Issue #316).
///
/// Derived from the training-corpus identity, so one corpus fixes the order
/// and a new corpus scrambles it.
pub fn exploration_seed(corpus_identity: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"neat-ai-ockham/corpus-seed/v1\0");
    hasher.update(corpus_identity.as_bytes());
    let digest = hasher.finalize();
    let mut head = [0u8; 8];
    head.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(head)
}

/// Hidden-neuron UUIDs ordered by [`explore_key`] — the random control order.
///
/// Each UUID's rank depends only on `seed` and itself (ties by UUID), so the
/// order is independent of how the creature enumerates its neurons and removing
/// one neuron never moves another (Issue #316).
pub fn random_order(creature: &CreatureExport, seed: u64) -> Vec<String> {
    let mut order: Vec<String> = creature
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "hidden")
        .map(|n| n.uuid.clone())
        .collect();
    order.sort_by_cached_key(|uuid| (explore_key(seed, uuid), uuid.clone()));
    order
}

/// Distinct synapse **visit keys**: a ranked prefix, then a shuffle (Issue #135, #308).
///
/// Every ordered pair the incumbent carries an edge on, once — typed pairs
/// included, because a typed edge is visited and fails closed rather than being
/// filtered out of the pool silently, and a blocked visit is still coverage.
/// Membership is still every pair: no weight, magnitude or contribution
/// threshold decides whether an edge is visited, because only the full-corpus
/// scorer accepts.
///
/// What weight × range now decides is the **order of a ranked prefix** (Issue
/// #308). An edge [`RankedEdges::product`] returns a product for — untyped, into
/// a smooth squash, destination fan left at two or more, weight outside the
/// band that already lost — is visited ahead of the shuffle, smallest
/// `|weight| × source range` first, ties by visit key. Paired full-corpus runs
/// kept accepting single-synapse deletions of exactly that shape which a
/// uniform shuffle reached late and a 1% screen could not see.
///
/// An eligible pair also carries a bare-deletion visit (Issue #309), which
/// shares its pair's product: in the ranked prefix the compensated key sorts
/// first (the shorter key) and the bare key right after it.
///
/// The rest are ordered by [`explore_key`] of their visit key (Issue #316), so
/// adding an edge cannot move any other visit, and the neuron order the
/// strategies produced for the same seed is untouched.
/// The orderings rank hidden neurons on feature vectors and keep doing exactly
/// that (#107). The sweep applies a deterministic interleave to this order, so
/// the same seed reproduces the same mixed order.
pub fn synapse_order(creature: &CreatureExport, stats: &ActivationStats, seed: u64) -> Vec<String> {
    let (mut order, rest) = synapse_order_parts(creature, stats, seed);
    order.extend(rest);
    order
}

/// [`synapse_order`] split into its ranked prefix and its explore-key tail.
///
/// The sweep needs the two apart (Issue #316): under the random control it
/// merges the tail with the hidden neurons by [`explore_key`], so the unbiased
/// visits of both kinds share one key order, while the ranked prefix keeps its
/// place as priority.
pub(crate) fn synapse_order_parts(
    creature: &CreatureExport,
    stats: &ActivationStats,
    seed: u64,
) -> (Vec<String>, Vec<String>) {
    let edges = RankedEdges::new(creature, stats);
    let mut ranked: Vec<(f64, String)> = Vec::new();
    let mut rest: Vec<String> = Vec::new();
    for key in crate::sweep::edge_visits(creature) {
        let Some((from, to)) = crate::sweep::parse_synapse_key(&key) else {
            continue;
        };
        match edges.product(from, to) {
            Some(product) => ranked.push((product, key)),
            None => rest.push(key),
        }
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    rest.sort_by_cached_key(|key| (explore_key(seed, key), key.clone()));
    (ranked.into_iter().map(|(_, key)| key).collect(), rest)
}

/// `|weight|` in this closed band already lost on the full corpus (Issue #308).
///
/// An edge in `[1e-6, 3e-6]` was scored and rejected in earlier paired runs, so
/// it is not ranked ahead of the shuffle; both ends are inside the band.
pub const RANKED_EDGE_LOST_BAND: (f64, f64) = (1e-6, 3e-6);

/// `true` when `neuron`'s squash is smooth: it parses, is not an aggregate and
/// is not one of the discontinuous squashes (Issue #308).
///
/// A missing squash is `IDENTITY`, as in `sweep::is_identity`.
fn has_smooth_squash(neuron: &NeuronExport) -> bool {
    // Core's `SquashType::is_discontinuous` is `pub(crate)` in neat-core v0.31.8, so this repeats its set.
    parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY")).is_ok_and(|squash| {
        !squash.is_aggregate()
            && !matches!(
                squash,
                SquashType::Step
                    | SquashType::Bipolar
                    | SquashType::StdInverse
                    | SquashType::Exponential
                    | SquashType::LogSigmoid
                    | SquashType::Tan
            )
    })
}

/// The structural shape of one creature's edges, indexed once (Issue #308, #309).
///
/// The one owner of which edges are untyped, singular and into a smooth squash
/// with fan to spare. [`RankedEdges`] adds weight and range on top of it, and
/// the bare-deletion visit asks [`Self::bare_deletable`]. Built in
/// O(synapses + neurons); the creature must not change while it is in use.
#[derive(Debug)]
pub struct EdgeShape<'a> {
    /// Synapse count and the first synapse per ordered `(from, to)` pair.
    pairs: HashMap<(&'a str, &'a str), (usize, &'a SynapseExport)>,
    /// Incoming synapse count per destination.
    fan_in: HashMap<&'a str, usize>,
    /// Outgoing synapse count per source.
    fan_out: HashMap<&'a str, usize>,
    neurons: HashMap<&'a str, &'a NeuronExport>,
    creature: &'a CreatureExport,
}

impl<'a> EdgeShape<'a> {
    /// Index `creature`'s edges and neurons.
    pub fn new(creature: &'a CreatureExport) -> Self {
        let mut pairs: HashMap<(&str, &str), (usize, &SynapseExport)> =
            HashMap::with_capacity(creature.synapses.len());
        let mut fan_in: HashMap<&str, usize> = HashMap::new();
        let mut fan_out: HashMap<&str, usize> = HashMap::new();
        for syn in &creature.synapses {
            pairs
                .entry((syn.from_uuid.as_str(), syn.to_uuid.as_str()))
                .and_modify(|(count, _)| *count += 1)
                .or_insert((1, syn));
            *fan_in.entry(syn.to_uuid.as_str()).or_insert(0) += 1;
            *fan_out.entry(syn.from_uuid.as_str()).or_insert(0) += 1;
        }
        let mut neurons = HashMap::with_capacity(creature.neurons.len());
        for n in &creature.neurons {
            neurons.entry(n.uuid.as_str()).or_insert(n);
        }
        Self {
            pairs,
            fan_in,
            fan_out,
            neurons,
            creature,
        }
    }

    /// The single untyped synapse on `(from, to)` when the cut leaves the
    /// destination's fan at two or more, else `None`.
    ///
    /// Requires: exactly one synapse on the pair; the standard role; a
    /// destination that exists with a smooth squash (see `has_smooth_squash`,
    /// which excludes aggregates, STEP, BIPOLAR and the other discontinuous
    /// squashes); and at least three incoming synapses on the destination.
    fn single_untyped(&self, from: &str, to: &str) -> Option<&'a SynapseExport> {
        let &(count, edge) = self.pairs.get(&(from, to))?;
        if count != 1 {
            return None;
        }
        if parse_synapse_type(edge.synapse_type.as_deref()) != SynapseType::Standard {
            return None;
        }
        let destination = self.neurons.get(to)?;
        if !has_smooth_squash(destination) {
            return None;
        }
        if self.fan_in.get(to).copied().unwrap_or(0) < 3 {
            return None;
        }
        Some(edge)
    }

    /// `true` when cutting only the synapse on `(from, to)` with no bias
    /// compensation is a valid edit that removes no neuron (Issue #309).
    ///
    /// The pair must satisfy the shared shape rule, and the source must not be
    /// one the cut would strand or core would fold regardless:
    ///
    /// - an **input** is never removed and validation asks nothing of its
    ///   outgoing edges, so it is eligible whatever its fan-out;
    /// - a **hidden** source needs at least two outgoing synapses, since losing
    ///   its last would leave it dead and cleanup would remove the neuron;
    /// - a **constant** (or any source whose neuron is not listed) is left out:
    ///   core folds a fixed source's value even with no statistics, so its
    ///   compensated cut is already the exact one.
    pub fn bare_deletable(&self, from: &str, to: &str) -> bool {
        if self.single_untyped(from, to).is_none() {
            return false;
        }
        match self.neurons.get(from).map(|n| n.neuron_type.as_str()) {
            None => crate::stats::is_input_uuid(self.creature, from),
            Some("hidden") => self.fan_out.get(from).copied().unwrap_or(0) >= 2,
            Some(_) => false,
        }
    }
}

/// The ranked-edge rule over one creature, indexed once (Issue #308).
///
/// Built in O(synapses + neurons) so a loop over every synapse asks
/// [`Self::product`] in O(1); rebuilding per edge is quadratic on a production
/// creature. The incumbent and statistics must not change while it is in use.
#[derive(Debug)]
pub struct RankedEdges<'a> {
    shape: EdgeShape<'a>,
    ranges: SourceRanges<'a>,
}

impl<'a> RankedEdges<'a> {
    /// Index `creature`'s edges and `stats`' source ranges.
    pub fn new(creature: &'a CreatureExport, stats: &'a ActivationStats) -> Self {
        Self {
            shape: EdgeShape::new(creature),
            ranges: SourceRanges::new(creature, stats),
        }
    }

    /// `|weight| × the source's observed activation range` for a rankable edge,
    /// or `None`. The one owner of the rule.
    ///
    /// `Some` only when all of these hold:
    ///
    /// - exactly one synapse sits on the ordered pair `(from, to)`;
    /// - it is untyped (no type, or one that parses to the standard role);
    /// - its weight is finite and `|weight|` is outside [`RANKED_EDGE_LOST_BAND`];
    /// - the destination exists and has a smooth squash (see `has_smooth_squash`);
    /// - the destination has at least three incoming synapses, so its fan stays
    ///   at two or more once this one is cut;
    /// - [`SourceRanges::get`] resolves the source and the product is finite.
    ///
    /// A small product means the source barely moves the destination's
    /// pre-activation, so the cut is nearly free, yet saves a synapse of
    /// complexity, a gain a sampled screen cannot see.
    pub fn product(&self, from: &str, to: &str) -> Option<f64> {
        let edge = self.shape.single_untyped(from, to)?;
        let magnitude = edge.weight.abs();
        if !magnitude.is_finite()
            || (RANKED_EDGE_LOST_BAND.0..=RANKED_EDGE_LOST_BAND.1).contains(&magnitude)
        {
            return None;
        }
        let product = magnitude * self.ranges.get(from)?;
        product.is_finite().then_some(product)
    }
}

/// One-off [`RankedEdges::product`]. Loops must build [`RankedEdges`] once instead.
pub fn ranked_edge_product(
    creature: &CreatureExport,
    stats: &ActivationStats,
    from: &str,
    to: &str,
) -> Option<f64> {
    RankedEdges::new(creature, stats).product(from, to)
}

/// Per-creature ranking signals, built once for the strategies that read them.
///
/// Topology does not change while an order is built, so each signal is walked
/// once per hidden neuron rather than once per comparison the sort makes.
#[derive(Debug)]
struct Signals<'a> {
    /// Cascade dry-run per hidden neuron (Issue #106).
    cascade: Option<HashMap<&'a str, CascadeEstimate>>,
    /// Downstream output sensitivity per hidden neuron (Issue #105).
    importance: Option<HashMap<&'a str, f64>>,
    /// Composite/learned feature vector per hidden neuron (Issue #107).
    features: Option<HashMap<String, CandidateFeatures>>,
}

impl Signals<'_> {
    /// Estimated cascade growth-unit saving for `uuid`, when one was computed.
    fn cascade_saving(&self, uuid: &str) -> Option<f64> {
        self.cascade.as_ref()?.get(uuid).map(|e| e.growth_units)
    }

    /// Downstream output sensitivity of `uuid`, when one was computed.
    fn importance(&self, uuid: &str) -> Option<f64> {
        self.importance.as_ref()?.get(uuid).copied()
    }

    /// Composite feature vector for `uuid`, when one was extracted.
    fn features(&self, uuid: &str) -> Option<&CandidateFeatures> {
        self.features.as_ref()?.get(uuid)
    }
}

/// Ranking key for `uuid` under `strategy`. Lower sorts earlier.
///
/// Neurons the statistics do not cover sort last rather than being dropped:
/// an ordering may never remove a neuron from the sweep.
fn rank_key(
    creature: &CreatureExport,
    stats: &ActivationStats,
    cfg: OrderingConfig<'_>,
    signals: &Signals<'_>,
    uuid: &str,
) -> f64 {
    let neuron_stats = stats.by_uuid(uuid);
    match cfg.strategy {
        Ordering::Random => 0.0,
        Ordering::LowVariance => neuron_stats.map_or(f64::INFINITY, |s| s.variance),
        Ordering::LowMeanAbs => neuron_stats.map_or(f64::INFINITY, |s| s.mean_abs),
        Ordering::NarrowRange => neuron_stats.map_or(f64::INFINITY, |s| s.max - s.min),
        Ordering::LowOutgoingContribution => neuron_stats.map_or(f64::INFINITY, |s| {
            s.mean_abs * outgoing_weight_sum(creature, uuid)
        }),
        Ordering::LowFanOut => creature
            .synapses
            .iter()
            .filter(|s| s.from_uuid == uuid)
            .count() as f64,
        // Negated so the largest structural saving sorts first.
        Ordering::HighGrowthSaving => {
            let touching = creature
                .synapses
                .iter()
                .filter(|s| s.from_uuid == uuid || s.to_uuid == uuid)
                .count();
            -growth_units(1, touching)
        }
        Ordering::IdentityFirst => {
            if crate::sweep::is_identity(creature, uuid) {
                0.0
            } else {
                1.0
            }
        }
        // Negated so the largest cascade saving sorts first. A neuron the
        // estimate does not cover, and one whose cut the transform would
        // refuse, sorts last rather than being dropped.
        Ordering::CascadeSaving => -signals.cascade_saving(uuid).unwrap_or(0.0),
        Ordering::CascadeRiskRatio => match (neuron_stats, signals.cascade_saving(uuid)) {
            // No predicted saving is a refused cut, not a free one: it ranks
            // last rather than dividing by zero.
            (Some(s), Some(saving)) if saving > 0.0 => {
                s.mean_abs * outgoing_weight_sum(creature, uuid) / saving
            }
            _ => f64::INFINITY,
        },
        // Topology alone: a neuron nothing downstream depends on is screened
        // first, whatever its activation statistics say.
        Ordering::LowOutputSensitivity => rankable(signals.importance(uuid)),
        // How loud the neuron is, scaled by how much of that survives to the
        // outputs. Either half missing ranks it last rather than dropping it.
        Ordering::LowEstimatedEffect => match (neuron_stats, signals.importance(uuid)) {
            (Some(s), Some(importance)) => rankable(Some(s.mean_abs * importance)),
            _ => f64::INFINITY,
        },
        // Negated so the largest expected pruning value sorts first. A neuron
        // the feature pass does not cover ranks last rather than being dropped.
        Ordering::Composite | Ordering::Learned => {
            let default_context = PriorityContext::new();
            let context = cfg.priority.unwrap_or(&default_context);
            match signals.features(uuid) {
                Some(f) => {
                    let value = match cfg.strategy {
                        Ordering::Learned => context
                            .learned_value(f)
                            .unwrap_or_else(|| context.composite_value(f)),
                        _ => context.composite_value(f),
                    };
                    -value
                }
                None => f64::INFINITY,
            }
        }
    }
}

/// A missing or undefined signal ranks last; a real one ranks on its value.
///
/// Screening early is a claim that a neuron is unlikely to matter, and neither
/// an absent estimate nor an unrepresentable one supports that claim.
fn rankable(value: Option<f64>) -> f64 {
    match value {
        Some(value) if !value.is_nan() => value,
        _ => f64::INFINITY,
    }
}

/// `Σ abs(weight)` over the synapses leaving `uuid` — the downstream reach.
fn outgoing_weight_sum(creature: &CreatureExport, uuid: &str) -> f64 {
    creature
        .synapses
        .iter()
        .filter(|s| s.from_uuid == uuid)
        .map(|s| s.weight.abs())
        .sum()
}

/// Interleave `ranked` with the random control, reserving `quota` of the slots.
///
/// Slot `i` is filled from the random order while the random share so far is
/// below `quota`; otherwise it takes the next unused ranked neuron. The result
/// is always a permutation of the same UUIDs.
pub(crate) fn blend(ranked: Vec<String>, random: &[String], quota: f64) -> Vec<String> {
    if quota <= 0.0 {
        return ranked;
    }
    let total = ranked.len();
    let mut used: HashSet<String> = HashSet::with_capacity(total);
    let mut out: Vec<String> = Vec::with_capacity(total);
    let (mut ranked_at, mut random_at, mut random_taken) = (0usize, 0usize, 0usize);
    while out.len() < total {
        let take_random = (random_taken as f64) < quota * (out.len() + 1) as f64;
        let (source, cursor) = if take_random {
            (random, &mut random_at)
        } else {
            (&ranked[..], &mut ranked_at)
        };
        while *cursor < source.len() && used.contains(&source[*cursor]) {
            *cursor += 1;
        }
        if *cursor >= source.len() {
            // That source is exhausted; drain whatever the other still holds.
            let other: &[String] = if take_random { &ranked } else { random };
            for uuid in other {
                if used.insert(uuid.clone()) {
                    out.push(uuid.clone());
                }
            }
            break;
        }
        let uuid = source[*cursor].clone();
        used.insert(uuid.clone());
        out.push(uuid);
        if take_random {
            random_taken += 1;
        }
    }
    out
}

/// Hidden-neuron visitation order for `cfg`, reproducible from `seed`.
///
/// The result is always a permutation of every hidden UUID: an ordering
/// reprioritises the sweep, it never shrinks it.
pub fn hidden_order(
    creature: &CreatureExport,
    stats: &ActivationStats,
    cfg: OrderingConfig<'_>,
    seed: u64,
) -> Vec<String> {
    let random = random_order(creature, seed);
    if cfg.strategy == Ordering::Random {
        return random;
    }
    // A learned run without a model is refused by `OrderingConfig::validate`
    // before the run starts. Reaching here means a caller skipped that gate, so
    // say what happened rather than presenting the hand-built ranking as the
    // learned one that was asked for.
    let strategy = cfg.effective_strategy();
    if strategy != cfg.strategy {
        crate::log::warn(&format!(
            "ordering `{}` has no fitted model; ranking by `{}` and recording it as such — \
             pass --ordering-model <model.json> to rank by the learned model (#107)",
            cfg.strategy.name(),
            strategy.name()
        ));
    }
    let cfg = OrderingConfig { strategy, ..cfg };
    // Topology does not change while the order is built, so every graph signal
    // is the creature's own index, walked once per hidden neuron rather than
    // once per comparison the sort makes.
    let cascade_index = cfg
        .strategy
        .needs_cascade()
        .then(|| CascadeIndex::new(creature));
    let sensitivity_index = cfg
        .strategy
        .needs_sensitivity()
        .then(|| SensitivityIndex::new(creature));
    // The same once-per-sweep contract for the composite feature vectors: one
    // index of the creature, one entry per hidden neuron (Issue #107).
    let default_context = PriorityContext::new();
    let features = cfg.strategy.needs_features().then(|| {
        crate::features::extract(
            creature,
            stats,
            &cfg.priority.unwrap_or(&default_context).evidence,
        )
    });
    let signals = Signals {
        cascade: cascade_index.as_ref().map(CascadeIndex::hidden_estimates),
        importance: sensitivity_index
            .as_ref()
            .map(SensitivityIndex::hidden_importance),
        features,
    };
    let mut keyed: Vec<(f64, String)> = random
        .iter()
        .map(|uuid| (rank_key(creature, stats, cfg, &signals, uuid), uuid.clone()))
        .collect();
    // Stable, so ties keep the unbiased random order behind them.
    keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let ranked: Vec<String> = keyed.into_iter().map(|(_, uuid)| uuid).collect();
    blend(ranked, &random, cfg.random_quota)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{creature, neuron, synapse};
    use crate::stats::{NeuronStats, STATS_FORMAT_VERSION, SampleSpec};

    /// Three hidden neurons with deliberately different signals.
    ///
    /// `h_flat` is nearly constant and quiet, `h_loud` is noisy with a heavy
    /// outgoing weight, `h_hub` is mid-range but has the largest fan-out.
    fn wired() -> CreatureExport {
        creature(
            1,
            2,
            vec![
                neuron("hidden", "h_flat", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_loud", 0.0, Some("TANH")),
                neuron("hidden", "h_hub", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
                neuron("output", "output-1", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_flat", 1.0),
                synapse("input-0", "h_loud", 1.0),
                synapse("input-0", "h_hub", 1.0),
                synapse("h_flat", "output-0", 0.5),
                synapse("h_loud", "output-0", 4.0),
                synapse("h_hub", "output-0", 1.0),
                synapse("h_hub", "output-1", 1.0),
            ],
        )
    }

    fn stats() -> ActivationStats {
        let rows = [
            // uuid, variance, mean_abs, min, max
            ("h_flat", 0.001, 0.01, -0.05, 0.05),
            ("h_loud", 4.000, 2.00, -6.00, 6.00),
            ("h_hub", 0.500, 0.40, -1.00, 1.00),
        ];
        ActivationStats {
            format_version: STATS_FORMAT_VERSION,
            creature_checksum: "t".into(),
            corpus_identity: "c".into(),
            record_count: 10,
            corpus_record_count: 10,
            sample: SampleSpec::full(),
            stopped_early: false,
            scan_ms: 0,
            from_cache: false,
            inputs: Vec::new(),
            probes: Vec::new(),
            neurons: rows
                .iter()
                .enumerate()
                .map(|(i, (uuid, variance, mean_abs, min, max))| NeuronStats {
                    uuid: (*uuid).into(),
                    neuron_index: i,
                    count: 10,
                    mean: 0.0,
                    variance: *variance,
                    std_dev: variance.sqrt(),
                    mean_abs: *mean_abs,
                    min: *min,
                    max: *max,
                })
                .collect(),
        }
    }

    fn order(strategy: Ordering) -> Vec<String> {
        hidden_order(&wired(), &stats(), OrderingConfig::new(strategy), 11)
    }

    #[test]
    fn every_ordering_is_a_permutation_of_the_hidden_neurons() {
        let expected = {
            let mut u: Vec<String> = vec!["h_flat".into(), "h_loud".into(), "h_hub".into()];
            u.sort();
            u
        };
        for strategy in Ordering::ALL {
            for quota in [0.0, 0.25, 0.5, 0.9] {
                let got = hidden_order(
                    &wired(),
                    &stats(),
                    OrderingConfig {
                        strategy: *strategy,
                        random_quota: quota,
                        priority: None,
                    },
                    3,
                );
                let mut sorted = got.clone();
                sorted.sort();
                assert_eq!(sorted, expected, "{strategy} quota={quota} lost a neuron");
            }
        }
    }

    #[test]
    fn a_fixed_seed_and_ordering_reproduce_the_same_visitation_order() {
        for strategy in Ordering::ALL {
            let cfg = OrderingConfig {
                strategy: *strategy,
                random_quota: 0.3,
                priority: None,
            };
            let a = hidden_order(&wired(), &stats(), cfg, 99);
            let b = hidden_order(&wired(), &stats(), cfg, 99);
            assert_eq!(a, b, "{strategy} is not reproducible");
        }
    }

    #[test]
    fn random_control_changes_with_the_seed() {
        let a = hidden_order(&wired(), &stats(), OrderingConfig::default(), 1);
        let b = hidden_order(&wired(), &stats(), OrderingConfig::default(), 2);
        assert_ne!(a, b);
    }

    #[test]
    fn low_variance_visits_the_flattest_neuron_first() {
        assert_eq!(order(Ordering::LowVariance), ["h_flat", "h_hub", "h_loud"]);
    }

    #[test]
    fn low_mean_abs_visits_the_quietest_neuron_first() {
        assert_eq!(order(Ordering::LowMeanAbs), ["h_flat", "h_hub", "h_loud"]);
    }

    #[test]
    fn narrow_range_visits_the_tightest_neuron_first() {
        assert_eq!(order(Ordering::NarrowRange), ["h_flat", "h_hub", "h_loud"]);
    }

    #[test]
    fn low_outgoing_contribution_multiplies_mean_abs_by_outgoing_weight() {
        // h_flat 0.01*0.5 = 0.005; h_hub 0.40*2.0 = 0.8; h_loud 2.00*4.0 = 8.0.
        assert_eq!(
            order(Ordering::LowOutgoingContribution),
            ["h_flat", "h_hub", "h_loud"]
        );
    }

    #[test]
    fn low_fan_out_visits_the_smallest_blast_radius_first() {
        // h_hub has two outgoing synapses; the others have one each, and the
        // random tie-break keeps them ahead of it.
        let got = order(Ordering::LowFanOut);
        assert_eq!(got[2], "h_hub", "{got:?}");
    }

    #[test]
    fn high_growth_saving_visits_the_biggest_structural_saving_first() {
        // h_hub touches three synapses; h_flat and h_loud touch two each.
        let got = order(Ordering::HighGrowthSaving);
        assert_eq!(got[0], "h_hub", "{got:?}");
    }

    /// `input-0 → f1 → f2 → hub → output-0`, beside a two-output `loud`.
    ///
    /// Every chain member touches two synapses and `loud` touches three, so
    /// `high-growth-saving` ranks `loud` first — yet cutting any chain member
    /// strands the other two, which only a cascade dry-run sees. `loud` is also
    /// the noisiest and most heavily weighted, so the risk ratio must leave it
    /// behind the quiet chain.
    fn cascading() -> CreatureExport {
        creature(
            1,
            2,
            vec![
                neuron("hidden", "f1", 0.0, Some("TANH")),
                neuron("hidden", "f2", 0.0, Some("TANH")),
                neuron("hidden", "hub", 0.0, Some("TANH")),
                neuron("hidden", "loud", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
                neuron("output", "output-1", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "f1", 1.0),
                synapse("f1", "f2", 1.0),
                synapse("f2", "hub", 1.0),
                synapse("hub", "output-0", 1.0),
                synapse("input-0", "loud", 1.0),
                synapse("loud", "output-0", 4.0),
                synapse("loud", "output-1", 3.0),
            ],
        )
    }

    /// Statistics for [`cascading`]: the chain is quiet, `loud` is not.
    fn cascading_stats() -> ActivationStats {
        let mut stats = stats();
        stats.neurons.clear();
        for (i, (uuid, mean_abs)) in [("f1", 0.02), ("f2", 0.03), ("hub", 0.01), ("loud", 3.0)]
            .iter()
            .enumerate()
        {
            stats.neurons.push(NeuronStats {
                uuid: (*uuid).into(),
                neuron_index: i,
                count: 10,
                mean: 0.0,
                variance: *mean_abs,
                std_dev: mean_abs.sqrt(),
                mean_abs: *mean_abs,
                min: -*mean_abs,
                max: *mean_abs,
            });
        }
        stats
    }

    fn cascading_order(strategy: Ordering) -> Vec<String> {
        hidden_order(
            &cascading(),
            &cascading_stats(),
            OrderingConfig::new(strategy),
            7,
        )
    }

    #[test]
    fn cascade_saving_visits_the_cuts_that_strand_the_most_structure_first() {
        // Cutting any chain member removes all three of them and four synapses
        // (3.4 units); `loud` reaches no further than its own edges (1.3).
        let got = cascading_order(Ordering::CascadeSaving);
        assert_eq!(got[3], "loud", "{got:?}");
        let mut chain = got[..3].to_vec();
        chain.sort();
        assert_eq!(chain, ["f1", "f2", "hub"], "{got:?}");
    }

    #[test]
    fn cascade_saving_outranks_the_edge_count_high_growth_saving_reads() {
        // `loud` touches three synapses to every chain member's two, so the
        // edge-count ranking tries it first and the cascade ranking tries it
        // last: the chain it cannot see is worth two and a half times more.
        let touching = cascading_order(Ordering::HighGrowthSaving);
        assert_eq!(touching[0], "loud", "{touching:?}");
        let cascade = cascading_order(Ordering::CascadeSaving);
        assert_eq!(cascade[3], "loud", "{cascade:?}");
    }

    #[test]
    fn cascade_risk_ratio_prefers_quiet_cuts_that_save_the_most_structure() {
        let got = cascading_order(Ordering::CascadeRiskRatio);
        // hub: 0.01 × 1.0 / 3.4. loud: 3.0 × 6.0 / 1.3 — the loudest neuron
        // with the smallest cascade is tried last however many edges it has.
        assert_eq!(got[0], "hub", "{got:?}");
        assert_eq!(got[3], "loud", "{got:?}");
    }

    /// Issue #106: the razor cannot build a cut whose fold hits an aggregate
    /// squash, so ranking one first spends a visit on a certain refusal. Both
    /// cascade strategies must leave it behind the cuts that can be built.
    #[test]
    fn a_cut_the_transform_would_refuse_ranks_behind_one_it_can_build() {
        let mut creature = cascading();
        // `hub` now feeds an aggregate, so cutting any chain member ends in a
        // fold the ablation refuses — even though the chain is the largest
        // topological cascade on the creature.
        creature
            .neurons
            .push(neuron("hidden", "agg", 0.0, Some("MAXIMUM")));
        creature.synapses.push(synapse("hub", "agg", 1.0));
        creature.synapses.push(synapse("agg", "output-1", 1.0));
        crate::fixtures::sort_synapses_canonically(&mut creature);
        let mut stats = cascading_stats();
        stats.neurons.push(NeuronStats {
            uuid: "agg".into(),
            neuron_index: 4,
            count: 10,
            mean: 0.0,
            variance: 0.1,
            std_dev: 0.316,
            mean_abs: 0.1,
            min: -0.1,
            max: 0.1,
        });
        for strategy in [Ordering::CascadeSaving, Ordering::CascadeRiskRatio] {
            let got = hidden_order(&creature, &stats, OrderingConfig::new(strategy), 7);
            assert_eq!(got[0], "loud", "{strategy}: {got:?}");
            assert!(got[1..].contains(&"hub".to_string()), "{strategy}: {got:?}");
        }
    }

    /// Composite context whose evidence records `wins` for `uuid`.
    fn context_with_history(uuid: &str, wins: usize) -> PriorityContext {
        let mut evidence = crate::features::PriorEvidence::new();
        for _ in 0..wins {
            evidence.add(
                &crate::learnings::Learning {
                    version: crate::learnings::LEARNINGS_FORMAT_VERSION,
                    scan_block_records: None,
                    uuid: uuid.into(),
                    kind: "ablation".into(),
                    outcome: crate::learnings::Outcome::Accepted,
                    unix_secs: 1,
                    host: "h".into(),
                    full_delta: None,
                    group: None,
                },
                1e-6,
            );
        }
        PriorityContext::with(evidence, None)
    }

    #[test]
    fn composite_visits_the_quiet_cut_that_saves_the_most_structure_first() {
        // `hub` is the quietest neuron on the largest cascade; `loud` is the
        // noisiest on the smallest. No single signal says both.
        let got = cascading_order(Ordering::Composite);
        assert_eq!(got[0], "hub", "{got:?}");
        assert_eq!(got[3], "loud", "{got:?}");
    }

    #[test]
    fn composite_outranks_the_single_signal_it_replaces() {
        // `high-growth-saving` reads only the edges touching the neuron, so it
        // spends its first visit on the noisiest, most heavily weighted neuron
        // on the creature. The composite reads the same edge count beside the
        // quietness and the cascade, and leaves that candidate last.
        let edges = cascading_order(Ordering::HighGrowthSaving);
        assert_eq!(edges[0], "loud", "{edges:?}");
        let composite = cascading_order(Ordering::Composite);
        assert_eq!(composite[3], "loud", "{composite:?}");
    }

    #[test]
    fn history_moves_a_candidate_forward_without_removing_any_other() {
        let creature = cascading();
        let stats = cascading_stats();
        let plain = hidden_order(
            &creature,
            &stats,
            OrderingConfig::new(Ordering::Composite),
            7,
        );
        let history = context_with_history("f1", 4);
        let hinted = hidden_order(
            &creature,
            &stats,
            OrderingConfig::new(Ordering::Composite).with_priority(&history),
            7,
        );
        let position = |order: &[String], uuid: &str| {
            order.iter().position(|u| u == uuid).expect("still present")
        };
        // `f1` and `f2` sit on the same cascade and are equally quiet, so
        // without history the ranking separates them by a hair — and the epochs
        // that once removed `f1` are what puts it in front.
        assert!(
            position(&plain, "f1") > position(&plain, "f2"),
            "the fixture must start with f2 ahead: {plain:?}"
        );
        assert!(
            position(&hinted, "f1") < position(&hinted, "f2"),
            "history must move the uuid earlier: {hinted:?} vs {plain:?}"
        );
        let mut sorted = hinted.clone();
        sorted.sort();
        assert_eq!(sorted, ["f1", "f2", "hub", "loud"], "{hinted:?}");
    }

    /// A model fitted to prefer exactly what the hand-built weights avoid.
    ///
    /// The rows say a **loud** neuron is the win, so a `learned` order that
    /// still puts the quiet one first is not reading the model.
    fn loud_preferring_model() -> crate::model::PriorityModel {
        let mean_abs = crate::features::FEATURE_NAMES
            .iter()
            .position(|n| *n == "logMeanAbs")
            .expect("schema carries logMeanAbs");
        let rows: Vec<crate::model::TrainingRow> = (0..40)
            .map(|i| {
                let loud = i % 2 == 0;
                let mut features = vec![0.0; crate::features::FEATURE_NAMES.len()];
                features[0] = 1.0;
                features[mean_abs] = if loud { 2.0 } else { 0.01 };
                crate::model::TrainingRow {
                    features,
                    win: loud,
                }
            })
            .collect();
        crate::model::PriorityModel::fit(&rows, crate::model::TrainingConfig::default())
            .expect("separable rows fit")
    }

    #[test]
    fn a_learned_ordering_ranks_by_its_model_not_the_hand_built_weights() {
        let context = PriorityContext::with(
            crate::features::PriorEvidence::new(),
            Some(loud_preferring_model()),
        );
        let learned = hidden_order(
            &cascading(),
            &cascading_stats(),
            OrderingConfig::new(Ordering::Learned).with_priority(&context),
            7,
        );
        assert_eq!(learned[0], "loud", "{learned:?}");
        // The hand-built composite is unchanged by the model's presence: the
        // two orderings are independent, which is what makes the comparison a
        // comparison.
        let composite = hidden_order(
            &cascading(),
            &cascading_stats(),
            OrderingConfig::new(Ordering::Composite).with_priority(&context),
            7,
        );
        assert_eq!(composite[0], "hub", "{composite:?}");
    }

    #[test]
    fn a_learned_ordering_without_a_model_is_refused_before_the_run_starts() {
        let err = OrderingConfig::new(Ordering::Learned)
            .validate_ranker()
            .unwrap_err();
        assert!(err.contains("--ordering-model"), "{err}");
        let empty = PriorityContext::new();
        let err = OrderingConfig::new(Ordering::Learned)
            .with_priority(&empty)
            .validate_ranker()
            .unwrap_err();
        assert!(err.contains("--ordering-model"), "{err}");
        let context = PriorityContext::with(
            crate::features::PriorEvidence::new(),
            Some(loud_preferring_model()),
        );
        assert!(
            OrderingConfig::new(Ordering::Learned)
                .with_priority(&context)
                .validate_ranker()
                .is_ok()
        );
    }

    #[test]
    fn a_learned_config_with_no_model_ranks_as_composite_and_says_so() {
        let modelless = OrderingConfig::new(Ordering::Learned);
        // The output is composite, so it is recorded as composite: nothing
        // downstream may file a hand-built order under the learned name.
        assert_eq!(modelless.effective_strategy(), Ordering::Composite);
        assert_eq!(
            hidden_order(&cascading(), &cascading_stats(), modelless, 7),
            cascading_order(Ordering::Composite)
        );
        let context = PriorityContext::with(
            crate::features::PriorEvidence::new(),
            Some(loud_preferring_model()),
        );
        let with_model = OrderingConfig::new(Ordering::Learned).with_priority(&context);
        assert_eq!(with_model.effective_strategy(), Ordering::Learned);
        for strategy in Ordering::ALL {
            assert_eq!(
                OrderingConfig::new(*strategy)
                    .with_priority(&context)
                    .effective_strategy(),
                *strategy,
                "{strategy} must rank as itself"
            );
        }
    }

    #[test]
    fn an_unmeasured_neuron_is_visited_last_under_the_composite_not_first() {
        let creature = cascading();
        let mut partial = cascading_stats();
        partial.neurons.retain(|n| n.uuid != "hub");
        let got = hidden_order(
            &creature,
            &partial,
            OrderingConfig::new(Ordering::Composite),
            7,
        );
        assert_eq!(got.len(), 4, "{got:?}");
        assert_eq!(got[3], "hub", "{got:?}");
    }

    #[test]
    fn a_neuron_without_statistics_ranks_last_under_the_risk_ratio() {
        let creature = cascading();
        let mut partial = cascading_stats();
        partial.neurons.retain(|n| n.uuid != "hub");
        let got = hidden_order(
            &creature,
            &partial,
            OrderingConfig::new(Ordering::CascadeRiskRatio),
            7,
        );
        assert_eq!(got.len(), 4, "{got:?}");
        assert_eq!(got[3], "hub", "{got:?}");
    }

    /// A loud neuron the topology mutes, beside two quieter ones that matter.
    ///
    /// `loud` fires hardest of all, but everything it produces reaches the
    /// output through a zero weight, so nothing downstream cares. `quiet` is
    /// barely audible yet feeds the output directly with weight 2, and `mid`
    /// sits between them. Activation statistics alone rank `loud` last; the
    /// output sensitivity ranks it first (Issue #105).
    fn attenuated() -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "loud", 0.0, Some("TANH")),
                neuron("hidden", "tap", 0.0, Some("TANH")),
                neuron("hidden", "quiet", 0.0, Some("TANH")),
                neuron("hidden", "mid", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "loud", 1.0),
                synapse("loud", "tap", 5.0),
                // The dead weight: nothing behind it reaches the output.
                synapse("tap", "output-0", 0.0),
                synapse("input-0", "quiet", 1.0),
                synapse("quiet", "output-0", 2.0),
                synapse("input-0", "mid", 1.0),
                synapse("mid", "output-0", 0.1),
            ],
        )
    }

    /// Statistics for [`attenuated`]: `loud` is by far the noisiest neuron.
    fn attenuated_stats() -> ActivationStats {
        let mut stats = stats();
        stats.neurons.clear();
        for (i, (uuid, mean_abs)) in [("loud", 3.0), ("tap", 0.2), ("quiet", 0.05), ("mid", 0.5)]
            .iter()
            .enumerate()
        {
            stats.neurons.push(NeuronStats {
                uuid: (*uuid).into(),
                neuron_index: i,
                count: 10,
                mean: 0.0,
                variance: *mean_abs,
                std_dev: mean_abs.sqrt(),
                mean_abs: *mean_abs,
                min: -*mean_abs,
                max: *mean_abs,
            });
        }
        stats
    }

    fn attenuated_order(strategy: Ordering) -> Vec<String> {
        hidden_order(
            &attenuated(),
            &attenuated_stats(),
            OrderingConfig::new(strategy),
            7,
        )
    }

    #[test]
    fn low_output_sensitivity_screens_the_neurons_nothing_downstream_depends_on_first() {
        // loud and tap reach the output through a zero weight (importance 0);
        // mid carries 0.1 and quiet carries 2.0.
        let got = attenuated_order(Ordering::LowOutputSensitivity);
        let mut muted = got[..2].to_vec();
        muted.sort();
        assert_eq!(muted, ["loud", "tap"], "{got:?}");
        assert_eq!(got[2], "mid", "{got:?}");
        assert_eq!(got[3], "quiet", "{got:?}");
    }

    #[test]
    fn low_estimated_effect_screens_the_loudest_neuron_first_when_nothing_downstream_cares() {
        // effect = mean_abs × importance: loud 3.0×0, tap 0.2×0, mid 0.5×0.1,
        // quiet 0.05×2.0. The activation-only ranking reads the opposite way.
        let effect = attenuated_order(Ordering::LowEstimatedEffect);
        let mut muted = effect[..2].to_vec();
        muted.sort();
        assert_eq!(muted, ["loud", "tap"], "{effect:?}");
        assert_eq!(effect[2], "mid", "{effect:?}");
        assert_eq!(effect[3], "quiet", "{effect:?}");
        let loudness = attenuated_order(Ordering::LowMeanAbs);
        assert_eq!(
            loudness[3], "loud",
            "the activation ranking visits the muted neuron last: {loudness:?}"
        );
    }

    #[test]
    fn the_estimated_effect_separates_neurons_the_topology_alone_ties() {
        // `soft` and `hard` have identical downstream topology, so the
        // sensitivity alone cannot order them; the activation scale can.
        let fixture = creature(
            1,
            1,
            vec![
                neuron("hidden", "soft", 0.0, Some("TANH")),
                neuron("hidden", "hard", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "soft", 1.0),
                synapse("soft", "output-0", 0.1),
                synapse("input-0", "hard", 1.0),
                synapse("hard", "output-0", 0.1),
            ],
        );
        let mut stats = stats();
        stats.neurons.clear();
        for (i, (uuid, mean_abs)) in [("soft", 0.01), ("hard", 2.0)].iter().enumerate() {
            stats.neurons.push(NeuronStats {
                uuid: (*uuid).into(),
                neuron_index: i,
                count: 10,
                mean: 0.0,
                variance: *mean_abs,
                std_dev: mean_abs.sqrt(),
                mean_abs: *mean_abs,
                min: -*mean_abs,
                max: *mean_abs,
            });
        }
        let index = crate::sensitivity::SensitivityIndex::new(&fixture);
        assert_eq!(index.importance("soft"), index.importance("hard"));
        let got = hidden_order(
            &fixture,
            &stats,
            OrderingConfig::new(Ordering::LowEstimatedEffect),
            7,
        );
        assert_eq!(got, ["soft", "hard"], "{got:?}");
    }

    #[test]
    fn a_neuron_the_sensitivity_covers_but_the_statistics_do_not_keeps_its_place() {
        let creature = attenuated();
        let mut partial = attenuated_stats();
        partial.neurons.retain(|n| n.uuid != "loud");
        // Topology-only ranking is unaffected by the missing statistics.
        let topological = hidden_order(
            &creature,
            &partial,
            OrderingConfig::new(Ordering::LowOutputSensitivity),
            5,
        );
        assert_eq!(topological.len(), 4, "{topological:?}");
        assert!(
            topological[..2].contains(&"loud".to_string()),
            "{topological:?}"
        );
        // The combined ranking cannot estimate an effect without an activation
        // scale, so it visits the neuron last rather than dropping it.
        let combined = hidden_order(
            &creature,
            &partial,
            OrderingConfig::new(Ordering::LowEstimatedEffect),
            5,
        );
        assert_eq!(combined.len(), 4, "{combined:?}");
        assert_eq!(combined[3], "loud", "{combined:?}");
    }

    #[test]
    fn a_recurrent_loop_is_not_screened_ahead_of_a_genuinely_muted_neuron() {
        // r1 ⇄ r2 with r2 → output-0: the loop has no first-order fixpoint, so
        // it must rank behind the neuron whose downstream weight is zero.
        let fixture = creature(
            1,
            1,
            vec![
                neuron("hidden", "r1", 0.0, Some("TANH")),
                neuron("hidden", "r2", 0.0, Some("TANH")),
                neuron("hidden", "muted", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "r1", 1.0),
                synapse("r1", "r2", 2.0),
                synapse("r2", "r1", 0.5),
                synapse("r2", "output-0", 7.0),
                synapse("input-0", "muted", 1.0),
                synapse("muted", "output-0", 0.0),
            ],
        );
        let mut stats = stats();
        stats.neurons.clear();
        for (i, uuid) in ["r1", "r2", "muted"].iter().enumerate() {
            stats.neurons.push(NeuronStats {
                uuid: (*uuid).into(),
                neuron_index: i,
                count: 10,
                mean: 0.0,
                variance: 0.5,
                std_dev: 0.5f64.sqrt(),
                mean_abs: 0.5,
                min: -0.5,
                max: 0.5,
            });
        }
        for strategy in [Ordering::LowOutputSensitivity, Ordering::LowEstimatedEffect] {
            let got = hidden_order(&fixture, &stats, OrderingConfig::new(strategy), 3);
            assert_eq!(got[0], "muted", "{strategy}: {got:?}");
            assert_eq!(got.len(), 3, "{strategy}: {got:?}");
        }
    }

    #[test]
    fn identity_first_visits_identity_neurons_ahead_of_the_rest() {
        let got = order(Ordering::IdentityFirst);
        assert_eq!(got[0], "h_flat", "{got:?}");
    }

    #[test]
    fn a_random_quota_reserves_exploration_slots_for_the_control() {
        let cfg = OrderingConfig {
            strategy: Ordering::LowVariance,
            random_quota: 0.9,
            priority: None,
        };
        let creature = wired();
        let stats = stats();
        // A heavy quota must reproduce the control order, not the ranking.
        let blended = hidden_order(&creature, &stats, cfg, 11);
        assert_eq!(blended, random_order(&creature, 11));
        // No quota must reproduce the pure ranking.
        let ranked = hidden_order(&creature, &stats, OrderingConfig::new(cfg.strategy), 11);
        assert_eq!(ranked[0], "h_flat");
    }

    #[test]
    fn a_neuron_without_statistics_is_visited_last_not_dropped() {
        let creature = wired();
        let mut partial = stats();
        partial.neurons.retain(|n| n.uuid != "h_flat");
        let got = hidden_order(
            &creature,
            &partial,
            OrderingConfig::new(Ordering::LowVariance),
            5,
        );
        assert_eq!(got.len(), 3, "{got:?}");
        assert_eq!(got[2], "h_flat", "{got:?}");
    }

    #[test]
    fn names_round_trip_and_unknown_names_list_the_valid_set() {
        for strategy in Ordering::ALL {
            assert_eq!(Ordering::parse(strategy.name()).unwrap(), *strategy);
            assert_eq!(strategy.to_string(), strategy.name());
        }
        let err = Ordering::parse("cleverest").unwrap_err();
        assert!(err.contains("cleverest"), "{err}");
        assert!(err.contains("low-variance"), "{err}");
        assert_eq!(Ordering::default(), Ordering::Random);
    }

    #[test]
    fn an_out_of_range_random_quota_names_the_flag() {
        let bad = OrderingConfig {
            strategy: Ordering::LowVariance,
            random_quota: 1.0,
            priority: None,
        };
        assert!(
            bad.validate()
                .unwrap_err()
                .contains("--ordering-random-quota")
        );
        assert!(
            OrderingConfig::new(Ordering::LowVariance)
                .validate()
                .is_ok()
        );
    }

    // ---------------------------------------------------------------------
    // Synapse visit order (Issue #135)
    // ---------------------------------------------------------------------

    /// One key per distinct pair, whatever the weight or the role.
    #[test]
    fn synapse_order_covers_every_distinct_pair_exactly_once() {
        let creature = wired();
        let order = synapse_order(&creature, &stats(), 3);
        // Every distinct pair, plus the bare deletion of each eligible one (#309).
        let mut expected = crate::sweep::edge_visits(&creature);
        expected.sort();
        expected.dedup();
        let mut got = order.clone();
        got.sort();
        assert_eq!(got, expected);
        assert_eq!(order.len(), got.len(), "a pair must not repeat");
        assert!(
            order
                .iter()
                .all(|k| crate::sweep::parse_synapse_key(k).is_some()),
            "{order:?}"
        );
    }

    /// A creature with no synapses yields no synapse visit — the empty case the
    /// interleave in `sweep` short-circuits on.
    #[test]
    fn a_creature_with_no_synapses_yields_no_synapse_visit() {
        let bare = creature(
            1,
            1,
            vec![neuron("output", "output-0", 0.0, Some("IDENTITY"))],
            Vec::new(),
        );
        assert!(synapse_order(&bare, &ActivationStats::empty(), 7).is_empty());
    }

    /// The same seed reproduces the shuffle; a different seed moves it.
    #[test]
    fn synapse_order_is_seed_deterministic() {
        let creature = wired();
        let stats = stats();
        assert_eq!(
            synapse_order(&creature, &stats, 11),
            synapse_order(&creature, &stats, 11)
        );
        assert_ne!(
            synapse_order(&creature, &stats, 11),
            synapse_order(&creature, &stats, 12)
        );
    }

    /// The two shuffles are separate streams: adding an edge cannot reshuffle
    /// the neuron order a strategy produced for the same seed.
    #[test]
    fn the_synapse_shuffle_does_not_disturb_the_neuron_shuffle() {
        let creature = wired();
        let neurons = random_order(&creature, 5);
        let mut wider = creature.clone();
        wider.synapses.push(synapse("h_flat", "output-1", 0.25));
        crate::fixtures::sort_synapses_canonically(&mut wider);
        assert_eq!(
            random_order(&wider, 5),
            neurons,
            "the neuron shuffle must not depend on the edge count"
        );
        assert_ne!(
            synapse_order(&wider, &stats(), 5).len(),
            synapse_order(&creature, &stats(), 5).len(),
            "the extra edge must be a visit"
        );
    }

    // ---------------------------------------------------------------------
    // Ranked prefix (Issue #308)
    // ---------------------------------------------------------------------

    /// A visit key written out literally, so the tests do not lean on `synapse_key`.
    fn lit(from: &str, to: &str) -> String {
        format!("synapse\u{1f}{from}\u{1f}{to}")
    }

    fn measured(uuid: &str, index: usize, min: f64, max: f64) -> NeuronStats {
        NeuronStats {
            uuid: uuid.into(),
            neuron_index: index,
            count: 10,
            mean: 0.0,
            variance: 0.1,
            std_dev: 0.1f64.sqrt(),
            mean_abs: 0.1,
            min,
            max,
        }
    }

    /// `h1`, `h2`, `h3` feed `d` (squash `squash`) with weights 0.5, 0.6, 0.7 and
    /// each spans a range of 1.0, so the products are 0.5, 0.6 and 0.7.
    fn ranked_fixture(squash: &str) -> (CreatureExport, ActivationStats) {
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("TANH")),
                neuron("hidden", "h2", 0.0, Some("TANH")),
                neuron("hidden", "h3", 0.0, Some("TANH")),
                neuron("hidden", "d", 0.0, Some(squash)),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("input-0", "h2", 1.0),
                synapse("input-0", "h3", 1.0),
                synapse("h1", "d", 0.5),
                synapse("h2", "d", 0.6),
                synapse("h3", "d", 0.7),
                synapse("d", "output-0", 1.0),
            ],
        );
        let mut stats = ActivationStats::empty();
        for (i, uuid) in ["h1", "h2", "h3"].iter().enumerate() {
            stats.neurons.push(measured(uuid, i, -0.5, 0.5));
        }
        (creature, stats)
    }

    fn set_weight(creature: &mut CreatureExport, from: &str, weight: f64) {
        for s in &mut creature.synapses {
            if s.from_uuid == from && s.to_uuid == "d" {
                s.weight = weight;
            }
        }
    }

    /// Asserts the whole order is a permutation, then returns its first `n` keys.
    fn prefix(creature: &CreatureExport, stats: &ActivationStats, n: usize) -> Vec<String> {
        let order = synapse_order(creature, stats, 9);
        assert_eq!(
            order.len(),
            crate::sweep::edge_visits(creature).len(),
            "{order:?}"
        );
        let mut unique = order.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), order.len(), "a pair must not repeat");
        order[..n].to_vec()
    }

    /// A production-shaped creature (thousands of neurons and synapses) orders
    /// as a permutation whose ranked prefix is sorted by product. No timing is
    /// asserted: the index keeps this linear, and the test only pins the result.
    #[test]
    fn synapse_order_on_a_large_creature_is_a_permutation_with_a_sorted_ranked_prefix() {
        const HIDDEN: usize = 2_000;
        let mut neurons = Vec::with_capacity(HIDDEN + 1);
        let mut synapses = Vec::new();
        let mut stats = ActivationStats::empty();
        for i in 0..HIDDEN {
            let uuid = format!("h{i}");
            neurons.push(neuron("hidden", &uuid, 0.0, Some("TANH")));
            stats
                .neurons
                .push(measured(&uuid, i, 0.0, 0.1 + (i % 17) as f64 * 0.1));
            synapses.push(synapse("input-0", &uuid, 0.3));
            for k in 1..10 {
                if i >= k {
                    let weight = 0.05 + ((i * 7 + k * 13) % 29) as f64 * 0.03;
                    synapses.push(synapse(&format!("h{}", i - k), &uuid, weight));
                }
            }
        }
        neurons.push(neuron("output", "output-0", 0.0, Some("IDENTITY")));
        synapses.push(synapse(&format!("h{}", HIDDEN - 1), "output-0", 1.0));
        let creature = creature(1, 1, neurons, synapses);
        assert!(creature.synapses.len() > 17_000);

        let order = synapse_order(&creature, &stats, 5);
        assert_eq!(order.len(), crate::sweep::edge_visits(&creature).len());
        let mut unique = order.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), order.len(), "a pair must not repeat");

        let edges = RankedEdges::new(&creature, &stats);
        let products: Vec<Option<f64>> = order
            .iter()
            .map(|key| {
                let (from, to) = crate::sweep::parse_synapse_key(key).unwrap();
                edges.product(from, to)
            })
            .collect();
        let ranked = products.iter().take_while(|p| p.is_some()).count();
        assert!(ranked > 1_000, "most edges rank: {ranked}");
        assert!(
            products[ranked..].iter().all(Option::is_none),
            "ranked edges form one prefix"
        );
        assert!(
            products[..ranked]
                .windows(2)
                .all(|w| w[0].unwrap() <= w[1].unwrap()),
            "ranked prefix sorted by product"
        );
    }

    #[test]
    fn ranked_edges_lead_the_order_smallest_product_first() {
        let (mut creature, mut stats) = ranked_fixture("TANH");
        // Products: h1 0.5 * 2.0 = 1.0, h2 0.6 * 1.0 = 0.6, h3 0.7 * 0.5 = 0.35.
        stats.neurons[0].min = -1.0;
        stats.neurons[0].max = 1.0;
        stats.neurons[2].min = 0.0;
        stats.neurons[2].max = 0.5;
        let want = [lit("h3", "d"), lit("h2", "d"), lit("h1", "d")];
        for seed in [1, 2, 3, 99] {
            let order = synapse_order(&creature, &stats, seed);
            assert_eq!(order[..3], want, "seed {seed}: {order:?}");
            assert_eq!(order.len(), 7);
        }
        // Weight, not just range, decides: shrinking h1's weight moves it first.
        set_weight(&mut creature, "h1", 0.1);
        let order = synapse_order(&creature, &stats, 1);
        assert_eq!(
            order[..3],
            [lit("h1", "d"), lit("h3", "d"), lit("h2", "d")],
            "{order:?}"
        );
    }

    #[test]
    fn equal_products_tie_by_visit_key() {
        let (mut creature, stats) = ranked_fixture("TANH");
        for from in ["h1", "h2", "h3"] {
            set_weight(&mut creature, from, 0.5);
        }
        let order = synapse_order(&creature, &stats, 4);
        assert_eq!(
            order[..3],
            [lit("h1", "d"), lit("h2", "d"), lit("h3", "d")],
            "{order:?}"
        );
    }

    #[test]
    fn a_typed_edge_stays_out_of_the_prefix_but_is_still_visited() {
        let (mut creature, stats) = ranked_fixture("TANH");
        assert_eq!(prefix(&creature, &stats, 3)[0], lit("h1", "d"), "control");
        creature.synapses.iter_mut().for_each(|s| {
            if s.from_uuid == "h1" {
                s.synapse_type = Some("positive".into());
            }
        });
        let head = prefix(&creature, &stats, 2);
        assert_eq!(head, [lit("h2", "d"), lit("h3", "d")]);
        let order = synapse_order(&creature, &stats, 9);
        assert_eq!(order.iter().filter(|k| **k == lit("h1", "d")).count(), 1);
    }

    #[test]
    fn an_aggregate_or_discontinuous_destination_ranks_nothing() {
        let (creature, stats) = ranked_fixture("TANH");
        assert_eq!(prefix(&creature, &stats, 1)[0], lit("h1", "d"), "control");
        for squash in ["MAXIMUM", "STEP"] {
            let (creature, stats) = ranked_fixture(squash);
            // With nothing ranked the order is the plain shuffle, so no edge into
            // `d` is forced to the head; all seven pairs are still visited.
            let order = synapse_order(&creature, &stats, 9);
            assert_eq!(order.len(), 7, "{squash}");
            for from in ["h1", "h2", "h3"] {
                assert!(
                    ranked_edge_product(&creature, &stats, from, "d").is_none(),
                    "{squash} from {from}"
                );
            }
        }
    }

    #[test]
    fn a_destination_left_with_one_incoming_edge_is_not_ranked() {
        let (mut creature, stats) = ranked_fixture("TANH");
        assert_eq!(prefix(&creature, &stats, 3).len(), 3, "control");
        creature.synapses.retain(|s| s.from_uuid != "h3");
        // d now has only h1 and h2 incoming: cutting one would leave a fan of 1.
        assert!(ranked_edge_product(&creature, &stats, "h1", "d").is_none());
        assert!(ranked_edge_product(&creature, &stats, "h2", "d").is_none());
        let order = synapse_order(&creature, &stats, 9);
        assert!(order.contains(&lit("h1", "d")) && order.contains(&lit("h2", "d")));
    }

    #[test]
    fn the_lost_weight_band_is_excluded_inclusively() {
        for (weight, ranked) in [
            (2e-6, false),
            (1e-6, false),
            (3e-6, false),
            (9e-7, true),
            (3.1e-6, true),
            (-2e-6, false),
        ] {
            let (mut creature, stats) = ranked_fixture("TANH");
            set_weight(&mut creature, "h1", weight);
            let head = prefix(&creature, &stats, 2);
            // The probe's product is far below the others', so it leads when ranked.
            assert_eq!(
                head[0] == lit("h1", "d"),
                ranked,
                "weight {weight}: {head:?}"
            );
            assert_eq!(
                ranked_edge_product(&creature, &stats, "h1", "d").is_some(),
                ranked,
                "weight {weight}"
            );
        }
    }

    #[test]
    fn an_unmeasured_source_is_not_ranked() {
        let (mut creature, mut stats) = ranked_fixture("TANH");
        assert_eq!(prefix(&creature, &stats, 3)[0], lit("h1", "d"), "control");
        stats.neurons.retain(|n| n.uuid != "h1");
        let head = prefix(&creature, &stats, 2);
        assert_eq!(head, [lit("h2", "d"), lit("h3", "d")]);
        assert!(synapse_order(&creature, &stats, 9).contains(&lit("h1", "d")));
        // A constant source is measured exactly, so it ranks with a zero product.
        creature.neurons.push(neuron("constant", "k", 0.5, None));
        creature.synapses.push(synapse("k", "d", 5.0));
        crate::fixtures::sort_synapses_canonically(&mut creature);
        assert_eq!(ranked_edge_product(&creature, &stats, "k", "d"), Some(0.0));
    }

    #[test]
    fn ranked_edge_product_is_weight_times_source_range() {
        let (mut creature, mut stats) = ranked_fixture("TANH");
        // h2 spans -1.5 ..= 2.5, a range of 4.0; weight -0.25 gives 1.0.
        stats.neurons[1].min = -1.5;
        stats.neurons[1].max = 2.5;
        set_weight(&mut creature, "h2", -0.25);
        assert_eq!(ranked_edge_product(&creature, &stats, "h2", "d"), Some(1.0));
        // An input source reads the input statistics.
        creature.synapses.push(synapse("input-0", "d", 0.5));
        crate::fixtures::sort_synapses_canonically(&mut creature);
        stats.inputs.push(measured("input-0", 0, 1.0, 4.0));
        assert_eq!(
            ranked_edge_product(&creature, &stats, "input-0", "d"),
            Some(1.5)
        );
        // No such pair, an output source and a duplicate pair are all None.
        assert!(ranked_edge_product(&creature, &stats, "h1", "h2").is_none());
        assert!(ranked_edge_product(&creature, &stats, "d", "output-0").is_none());
        creature
            .synapses
            .push(crate::fixtures::typed_synapse("h2", "d", 0.1, "negative"));
        assert!(ranked_edge_product(&creature, &stats, "h2", "d").is_none());
    }

    /// Eight hidden neurons, each fed by the input and feeding the output.
    ///
    /// Unmeasured statistics rank no edge, so every synapse is in the
    /// explore-key tail (Issue #316).
    fn fan_of(n: usize) -> CreatureExport {
        let mut neurons: Vec<NeuronExport> = (0..n)
            .map(|i| neuron("hidden", &format!("h{i}"), 0.0, Some("TANH")))
            .collect();
        neurons.push(neuron("output", "output-0", 0.0, Some("IDENTITY")));
        let mut synapses = Vec::new();
        for i in 0..n {
            synapses.push(synapse("input-0", &format!("h{i}"), 1.0));
            synapses.push(synapse(&format!("h{i}"), "output-0", 1.0));
        }
        creature(1, 1, neurons, synapses)
    }

    #[test]
    fn exploration_orders_ignore_enumeration_order() {
        let forward = fan_of(8);
        let mut reversed = forward.clone();
        reversed.neurons.reverse();
        reversed.synapses.reverse();
        assert_eq!(
            random_order(&forward, 17),
            random_order(&reversed, 17),
            "the random order depends on how neurons are listed"
        );
        let stats = ActivationStats::empty();
        assert_eq!(
            synapse_order(&forward, &stats, 17),
            synapse_order(&reversed, &stats, 17),
            "the synapse order depends on how synapses are listed"
        );
    }

    #[test]
    fn removing_an_unrelated_visit_leaves_the_survivors_in_order() {
        let full = fan_of(8);
        let stats = ActivationStats::empty();
        let before = random_order(&full, 5);
        let mut smaller = full.clone();
        smaller.neurons.retain(|n| n.uuid != "h3");
        smaller
            .synapses
            .retain(|s| s.from_uuid != "h3" && s.to_uuid != "h3");
        let expected: Vec<String> = before.iter().filter(|u| *u != "h3").cloned().collect();
        assert_eq!(random_order(&smaller, 5), expected);

        let tail_before = synapse_order(&full, &stats, 5);
        let dropped = crate::sweep::synapse_key("input-0", "h2");
        let mut fewer = full.clone();
        fewer
            .synapses
            .retain(|s| !(s.from_uuid == "input-0" && s.to_uuid == "h2"));
        let expected: Vec<String> = tail_before
            .iter()
            .filter(|k| **k != dropped)
            .cloned()
            .collect();
        assert_eq!(synapse_order(&fewer, &stats, 5), expected);
    }

    #[test]
    fn a_corpus_identity_fixes_the_seed_and_a_new_corpus_scrambles_the_order() {
        assert_eq!(exploration_seed("corpus-a"), exploration_seed("corpus-a"));
        let (a, b) = (exploration_seed("corpus-a"), exploration_seed("corpus-b"));
        assert_ne!(a, b);
        let creature = fan_of(8);
        assert_ne!(random_order(&creature, a), random_order(&creature, b));
        assert_ne!(
            synapse_order(&creature, &ActivationStats::empty(), a),
            synapse_order(&creature, &ActivationStats::empty(), b)
        );
        assert_eq!(explore_key(a, "h1"), explore_key(a, "h1"));
        assert_ne!(explore_key(a, "h1"), explore_key(b, "h1"));
    }

    /// Issue #309: the bare deletion shares its pair's product, so in the ranked
    /// prefix it follows the compensated key; an ineligible pair has only the
    /// compensated key.
    #[test]
    fn the_bare_key_follows_the_compensated_key_in_the_ranked_prefix() {
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "src", 0.0, Some("TANH")),
                neuron("hidden", "h2", 0.0, Some("TANH")),
                neuron("hidden", "d", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "src", 1.0),
                synapse("input-0", "h2", 1.0),
                synapse("input-0", "d", 0.8),
                synapse("src", "d", 0.5),
                synapse("h2", "d", 0.5),
                synapse("src", "output-0", 0.3),
                synapse("d", "output-0", 1.0),
            ],
        );
        let mut stats = ActivationStats::empty();
        for (i, uuid) in ["src", "h2"].iter().enumerate() {
            stats.neurons.push(measured(uuid, i, -0.5, 0.5));
        }
        let (ranked, _) = synapse_order_parts(&creature, &stats, 4);
        let comp = crate::sweep::synapse_key("src", "d");
        let bare = crate::sweep::bare_deletion_key("src", "d");
        let at = ranked.iter().position(|k| *k == comp).expect("ranked");
        assert_eq!(ranked[at + 1], bare);
        let h2_edge = crate::sweep::synapse_key("h2", "d");
        assert!(ranked.contains(&h2_edge));
        assert!(!ranked.contains(&crate::sweep::bare_deletion_key("h2", "d")));
        let all = synapse_order(&creature, &stats, 4);
        assert_eq!(all.len(), crate::sweep::edge_visits(&creature).len());
    }
}
