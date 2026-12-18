//! Exact cost-aware IDENTITY neuron collapse (Issue #5).
//!
//! For a hidden IDENTITY neuron
//!
//! ```text
//! y = bias_y + Σ(x_k * a_k)
//! ```
//!
//! and an ordinary outgoing synapse `y → z` with weight `b`, eliminate `y` by
//!
//! ```text
//! bias_z += bias_y * b
//! x_k → z  weight += a_k * b
//! ```
//!
//! Parallel synapses merge by adding weights. The automatic transform is
//! emitted only when NEAT growth units fall (`hidden + synapses/10`), unless
//! an explicit experimental override requests otherwise. Typed/aggregate
//! synapses are skipped, never guessed.

use std::fmt;

use neat_core::{CreatureExport, SquashType, SynapseExport, parse_squash_name};
use serde::Serialize;

use crate::ablation::{CleanupRefusal, StructureSnapshot, TransformClass, core_cleanup};
use crate::blocked::BlockedReason;
use crate::fixtures::sort_synapses_canonically;
use crate::incumbent::validate_creature;

/// Options for [`collapse_identity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CollapseOptions {
    /// When true, emit even if growth units rise. Default is false.
    pub allow_cost_increase: bool,
}

/// Why an IDENTITY collapse was not emitted.
#[derive(Debug, Clone, PartialEq)]
pub enum CollapseSkip {
    /// No listed neuron has this UUID.
    UnknownNeuron(String),
    /// Only hidden neurons collapse.
    NotHidden {
        /// Requested UUID.
        uuid: String,
        /// Declared type.
        neuron_type: String,
    },
    /// Squash is missing or not IDENTITY.
    NotIdentity {
        /// Neuron UUID.
        uuid: String,
        /// Declared squash.
        squash: String,
    },
    /// A synapse incident to the transform is typed.
    TypedSynapse {
        /// Source UUID.
        from_uuid: String,
        /// Destination UUID.
        to_uuid: String,
        /// Role name.
        synapse_type: String,
    },
    /// Downstream target is an aggregate squash.
    AggregateTarget {
        /// Target UUID.
        uuid: String,
        /// Squash name.
        squash: String,
    },
    /// Bypass would create a self-connection.
    SelfLoop {
        /// The UUID that would connect to itself.
        uuid: String,
    },
    /// Automatic collapse would raise growth units.
    CostIncrease {
        /// Growth units before.
        before: f64,
        /// Growth units after.
        after: f64,
    },
    /// The collapse would break a frozen neuron or synapse (Issue #328).
    Frozen(String),
    /// Final candidate failed `creature.validate()`.
    Invalid(String),
}

impl CollapseSkip {
    /// The reason code this skip is counted under (Issue #103).
    ///
    /// A collapse skip only reaches a screen record when the ablation fallback
    /// has nothing to work with, so these codes describe the collapse itself
    /// rather than the missing statistic beside it.
    pub fn blocked_reason(&self) -> BlockedReason {
        match self {
            // Shapes the *exact collapse* does not model — a typed edge out, a
            // bypass that would self-connect, a downstream aggregate that does
            // not sum — and requests naming structure the incumbent does not
            // carry. None is a topology the razor cannot prune: the shared
            // engine rewrites them since #182, and since Issue #200 it converts
            // a one-edge aggregate target, folds a zero-edge one and otherwise
            // drops the term as an approximate transform. So these are findings
            // about this transform, not a category (Issues #192, #200).
            Self::AggregateTarget { .. }
            | Self::UnknownNeuron(_)
            | Self::NotHidden { .. }
            | Self::TypedSynapse { .. }
            | Self::SelfLoop { .. } => BlockedReason::Other,
            Self::Frozen(_) => BlockedReason::Frozen,
            Self::Invalid(_) => BlockedReason::ValidationFailed,
            // An IDENTITY that costs more to collapse than to keep, and a
            // neuron that was never IDENTITY, are both explicit findings
            // rather than a category the razor could build a path for.
            Self::NotIdentity { .. } | Self::CostIncrease { .. } => BlockedReason::Other,
        }
    }
}

impl fmt::Display for CollapseSkip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNeuron(u) => write!(f, "no neuron `{u}`"),
            Self::NotHidden { uuid, neuron_type } => {
                write!(f, "`{uuid}` is {neuron_type}, not hidden")
            }
            Self::NotIdentity { uuid, squash } => {
                write!(f, "`{uuid}` squash `{squash}` is not IDENTITY")
            }
            Self::TypedSynapse {
                from_uuid,
                to_uuid,
                synapse_type,
            } => write!(
                f,
                "typed synapse `{from_uuid}`→`{to_uuid}` ({synapse_type}); skipped"
            ),
            Self::AggregateTarget { uuid, squash } => {
                write!(f, "aggregate target `{uuid}` (`{squash}`); skipped")
            }
            Self::SelfLoop { uuid } => {
                write!(f, "collapse of `{uuid}` would create a self-connection")
            }
            Self::CostIncrease { before, after } => write!(
                f,
                "IDENTITY collapse raises growth units {before} → {after}; skipped"
            ),
            Self::Frozen(m) => write!(f, "frozen, left in place: {m}"),
            Self::Invalid(m) => write!(f, "candidate failed creature.validate(): {m}"),
        }
    }
}

impl From<CleanupRefusal> for CollapseSkip {
    fn from(refusal: CleanupRefusal) -> Self {
        match refusal {
            CleanupRefusal::Frozen(m) => Self::Frozen(m),
            CleanupRefusal::Refused(m) => Self::Invalid(m),
        }
    }
}

/// One `x_k → z` synapse written or merged during collapse.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BypassedSynapse {
    /// Source UUID (`x_k`).
    pub from_uuid: String,
    /// Destination UUID (`z`).
    pub to_uuid: String,
    /// `a_k * b` added to the destination weight.
    pub added_weight: f64,
    /// Weight after merge.
    pub weight_after: f64,
    /// True when an existing parallel synapse absorbed the weight.
    pub merged: bool,
}

/// Record of one emitted IDENTITY collapse.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct IdentityCollapse {
    /// Collapsed hidden-neuron UUID.
    pub uuid: String,
    /// Always [`TransformClass::Exact`].
    pub transform_class: TransformClass,
    /// Bias of the removed IDENTITY neuron.
    pub bias: f64,
    /// Downstream bias updates `bias_z += bias_y * b`.
    pub bias_updates: Vec<(String, f64, f64)>,
    /// Bypassed / merged synapses.
    pub bypasses: Vec<BypassedSynapse>,
    /// Exact signed-zero edges the canonical zero finalisation removed after
    /// the edit (Issue #304): a bypass product `a·b` that cancelled, or
    /// underflowed, to `±0.0`. Reported so the operation stays truthful when
    /// edges vanish; never an epsilon — the shared core rule owns the zero.
    #[serde(default)]
    pub removed_zero_edges: usize,
    /// Structure before.
    pub before: StructureSnapshot,
    /// Structure after.
    pub after: StructureSnapshot,
    /// Validated candidate.
    #[serde(skip)]
    pub creature: CreatureExport,
}

/// Collapse hidden IDENTITY neuron `uuid` on a clone of `incumbent`.
pub fn collapse_identity(
    incumbent: &CreatureExport,
    uuid: &str,
    options: CollapseOptions,
) -> Result<IdentityCollapse, CollapseSkip> {
    let neuron = incumbent
        .neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .ok_or_else(|| CollapseSkip::UnknownNeuron(uuid.to_string()))?;
    if neuron.neuron_type != "hidden" {
        return Err(CollapseSkip::NotHidden {
            uuid: uuid.to_string(),
            neuron_type: neuron.neuron_type.clone(),
        });
    }
    let squash_name = neuron.squash.as_deref().unwrap_or("IDENTITY");
    match parse_squash_name(squash_name) {
        Ok(SquashType::Identity) => {}
        _ => {
            return Err(CollapseSkip::NotIdentity {
                uuid: uuid.to_string(),
                squash: squash_name.to_string(),
            });
        }
    }
    let bias_y = neuron.bias;

    let incoming: Vec<SynapseExport> = incumbent
        .synapses
        .iter()
        .filter(|s| s.to_uuid == uuid)
        .cloned()
        .collect();
    let outgoing: Vec<SynapseExport> = incumbent
        .synapses
        .iter()
        .filter(|s| s.from_uuid == uuid)
        .cloned()
        .collect();
    for syn in incoming.iter().chain(&outgoing) {
        if let Some(ty) = &syn.synapse_type {
            return Err(CollapseSkip::TypedSynapse {
                from_uuid: syn.from_uuid.clone(),
                to_uuid: syn.to_uuid.clone(),
                synapse_type: ty.clone(),
            });
        }
    }
    for syn in &outgoing {
        let target = incumbent
            .neurons
            .iter()
            .find(|n| n.uuid == syn.to_uuid)
            .ok_or_else(|| CollapseSkip::UnknownNeuron(syn.to_uuid.clone()))?;
        let t_name = target.squash.as_deref().unwrap_or("IDENTITY");
        if parse_squash_name(t_name).is_ok_and(|s| s.is_aggregate()) {
            return Err(CollapseSkip::AggregateTarget {
                uuid: target.uuid.clone(),
                squash: t_name.to_string(),
            });
        }
        for src in &incoming {
            if src.from_uuid == syn.to_uuid {
                return Err(CollapseSkip::SelfLoop {
                    uuid: src.from_uuid.clone(),
                });
            }
        }
    }

    let before = StructureSnapshot::of(incumbent);
    let collapsed =
        neat_core::collapse_identity_target(incumbent, uuid).map_err(|error| match error {
            neat_core::IdentityTargetError::TypedParallel {
                from_uuid, to_uuid, ..
            } => CollapseSkip::TypedSynapse {
                from_uuid,
                to_uuid,
                synapse_type: "existing-typed".into(),
            },
            frozen @ neat_core::IdentityTargetError::FrozenTopology(_) => {
                CollapseSkip::Frozen(frozen.to_string())
            }
            other => CollapseSkip::Invalid(other.to_string()),
        })?;
    let mut working = collapsed.creature;
    let bias_updates = collapsed.bias_updates;
    let bypasses = collapsed
        .bypasses
        .into_iter()
        .map(|b| BypassedSynapse {
            from_uuid: b.from_uuid,
            to_uuid: b.to_uuid,
            added_weight: b.added_weight,
            weight_after: b.weight_after,
            merged: b.merged,
        })
        .collect();

    core_cleanup(&mut working)?;
    // The canonical zero finalisation (Issue #304): core's target transform
    // refuses a bypass that would create an exact ±0.0 edge (#909), so none
    // arises from this collapse, but the scorer must still not be asked to
    // judge redundant zero structure the incumbent carried; core's role-aware
    // zero prune (released #893) removes it once per completed edit. Genuinely required roles and zero terms that count (a MINIMUM
    // or MAXIMUM term) survive untouched — that is the shared rule, not a local
    // one.
    let zero_prune = neat_core::prune_zero_weight_synapses(&working);
    let removed_zero_edges = zero_prune.removed_zero_synapses;
    if removed_zero_edges > 0 {
        working = zero_prune.creature;
    }
    // A pruned edge can strand its source with nothing left to read it; the
    // cleanup fixed point (the shared #894 recursive compaction) removes that
    // dead structure rather than leaving an invalid creature behind.
    core_cleanup(&mut working)?;
    sort_synapses_canonically(&mut working);

    let after = StructureSnapshot::of(&working);
    if !options.allow_cost_increase && after.growth_units >= before.growth_units {
        return Err(CollapseSkip::CostIncrease {
            before: before.growth_units,
            after: after.growth_units,
        });
    }

    validate_creature(&working).map_err(|e| CollapseSkip::Invalid(e.to_string()))?;

    Ok(IdentityCollapse {
        uuid: uuid.to_string(),
        transform_class: TransformClass::Exact,
        bias: bias_y,
        bias_updates,
        bypasses,
        removed_zero_edges,
        before,
        after,
        creature: working,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{creature, neuron, synapse};
    use crate::incumbent::validate_creature;
    use neat_core::compile_creature;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
    }

    fn one_in_one_out(bias: f64, w_in: f64, w_out: f64) -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", bias, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", w_in),
                synapse("h1", "output-0", w_out),
            ],
        )
    }

    fn weight(creature: &CreatureExport, from: &str, to: &str) -> f64 {
        creature
            .synapses
            .iter()
            .find(|s| s.from_uuid == from && s.to_uuid == to)
            .map(|s| s.weight)
            .unwrap_or(0.0)
    }

    fn bias(creature: &CreatureExport, uuid: &str) -> f64 {
        creature
            .neurons
            .iter()
            .find(|n| n.uuid == uuid)
            .map(|n| n.bias)
            .unwrap()
    }

    fn outputs_1(creature: &CreatureExport, xs: &[f32]) -> Vec<f32> {
        let mut net = compile_creature(creature).unwrap();
        xs.iter().map(|&x| net.activate(&[x], 1)[0]).collect()
    }

    #[test]
    fn target_collapse_preserves_parallel_cross_products_and_both_biases() {
        let parent = creature(
            2,
            2,
            vec![
                neuron("hidden", "relay", 0.5, Some("IDENTITY")),
                neuron("output", "output-0", 0.25, Some("IDENTITY")),
                neuron("output", "output-1", -1.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "relay", 2.0),
                synapse("input-1", "relay", -3.0),
                synapse("input-0", "output-0", 5.0),
                synapse("relay", "output-0", 4.0),
                synapse("relay", "output-1", -2.0),
            ],
        );
        let original = parent.clone();
        let result = collapse_identity(&parent, "relay", CollapseOptions::default())
            .unwrap()
            .creature;
        assert_eq!(parent, original);
        assert!(result.neurons.iter().all(|n| n.uuid != "relay"));
        // 0.25 + 0.5*4, and -1 + 0.5*(-2).
        assert_eq!(
            result.neurons.iter().map(|n| n.bias).collect::<Vec<_>>(),
            vec![2.25, -2.0]
        );
        for (from, to, expected) in [
            ("input-0", "output-0", 13.0),
            ("input-1", "output-0", -12.0),
            ("input-0", "output-1", -4.0),
            ("input-1", "output-1", 6.0),
        ] {
            // Existing 5 + 2*4, then the other three incoming*outgoing products.
            assert_eq!(
                result
                    .synapses
                    .iter()
                    .find(|s| s.from_uuid == from && s.to_uuid == to)
                    .unwrap()
                    .weight,
                expected
            );
        }
        assert_eq!(result.synapses.len(), 2 * 2);
    }

    #[test]
    fn zero_bias_one_in_one_out_collapses_to_the_product_synapse() {
        let incumbent = one_in_one_out(0.0, 2.0, 1.0);
        validate_creature(&incumbent).unwrap();
        let result = collapse_identity(&incumbent, "h1", CollapseOptions::default()).unwrap();
        assert_eq!(result.transform_class, TransformClass::Exact);
        assert!(result.creature.neurons.iter().all(|n| n.uuid != "h1"));
        assert!(close(weight(&result.creature, "input-0", "output-0"), 2.0));
        assert!(close(bias(&result.creature, "output-0"), 0.0));
        validate_creature(&result.creature).unwrap();
        let xs = [0.0f32, 1.0, -3.0];
        let before = outputs_1(&incumbent, &xs);
        let after = outputs_1(&result.creature, &xs);
        for (a, b) in before.iter().zip(&after) {
            assert!((a - b).abs() <= 1e-5);
        }
        assert_eq!(incumbent.neurons.len(), 2, "incumbent unchanged");
    }

    #[test]
    fn non_zero_bias_updates_downstream_exactly() {
        let incumbent = one_in_one_out(0.5, 2.0, 3.0);
        let result = collapse_identity(&incumbent, "h1", CollapseOptions::default()).unwrap();
        assert!(close(bias(&result.creature, "output-0"), 0.5 * 3.0));
        assert!(close(weight(&result.creature, "input-0", "output-0"), 6.0));
        let xs = [-1.0f32, 0.0, 2.0];
        let before = outputs_1(&incumbent, &xs);
        let after = outputs_1(&result.creature, &xs);
        for (a, b) in before.iter().zip(&after) {
            assert!((a - b).abs() <= 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn multiple_in_multiple_out_preserves_outputs() {
        let incumbent = creature(
            2,
            2,
            vec![
                neuron("hidden", "h1", 0.5, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
                neuron("output", "output-1", 0.1, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("input-1", "h1", 3.0),
                synapse("h1", "output-0", 2.0),
                synapse("h1", "output-1", 4.0),
            ],
        );
        validate_creature(&incumbent).unwrap();
        let result = collapse_identity(&incumbent, "h1", CollapseOptions::default()).unwrap();
        assert!(close(bias(&result.creature, "output-0"), 0.5 * 2.0));
        assert!(close(bias(&result.creature, "output-1"), 0.1 + 0.5 * 4.0));
        assert!(close(weight(&result.creature, "input-0", "output-0"), 2.0));
        assert!(close(weight(&result.creature, "input-0", "output-1"), 4.0));
        assert!(close(weight(&result.creature, "input-1", "output-0"), 6.0));
        assert!(close(weight(&result.creature, "input-1", "output-1"), 12.0));
        let mut net_a = compile_creature(&incumbent).unwrap();
        let mut net_b = compile_creature(&result.creature).unwrap();
        for x0 in [0.0f32, 1.0, -0.5] {
            for x1 in [0.0f32, 2.0, -1.0] {
                let a = net_a.activate(&[x0, x1], 2);
                let b = net_b.activate(&[x0, x1], 2);
                for (u, v) in a.iter().zip(&b) {
                    assert!((u - v).abs() <= 1e-5, "{x0},{x1}: {a:?} vs {b:?}");
                }
            }
        }
        validate_creature(&result.creature).unwrap();
    }

    #[test]
    fn parallel_synapses_merge_by_adding_weights() {
        let incumbent = creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("h1", "output-0", 1.0),
                synapse("input-0", "output-0", 0.5),
            ],
        );
        validate_creature(&incumbent).unwrap();
        let result = collapse_identity(&incumbent, "h1", CollapseOptions::default()).unwrap();
        assert_eq!(result.creature.synapses.len(), 1);
        assert!(close(weight(&result.creature, "input-0", "output-0"), 1.5));
        assert!(result.bypasses.iter().any(|b| b.merged));
        validate_creature(&result.creature).unwrap();
    }

    #[test]
    fn cost_increasing_automatic_collapse_is_rejected() {
        let n = 5usize;
        let mut neurons = vec![neuron("hidden", "h1", 0.0, Some("IDENTITY"))];
        let mut synapses = Vec::new();
        for i in 0..n {
            neurons.push(neuron(
                "output",
                &format!("output-{i}"),
                0.0,
                Some("IDENTITY"),
            ));
            synapses.push(synapse(&format!("input-{i}"), "h1", 1.0));
            synapses.push(synapse("h1", &format!("output-{i}"), 1.0));
        }
        let incumbent = creature(n, n, neurons, synapses);
        validate_creature(&incumbent).unwrap();
        let before = StructureSnapshot::of(&incumbent);
        let err = collapse_identity(&incumbent, "h1", CollapseOptions::default()).unwrap_err();
        match err {
            CollapseSkip::CostIncrease {
                before: b,
                after: a,
            } => {
                assert!(a > b, "{a} should exceed {b}");
                assert!(close(b, before.growth_units));
            }
            other => panic!("expected CostIncrease, got {other}"),
        }
        let forced = collapse_identity(
            &incumbent,
            "h1",
            CollapseOptions {
                allow_cost_increase: true,
            },
        )
        .unwrap();
        assert!(forced.after.growth_units > forced.before.growth_units);
        validate_creature(&forced.creature).unwrap();
    }

    /// An IDENTITY feeding an aggregate target is refused by the *exact*
    /// collapse — the bypass would change what the aggregate reduces — and that
    /// refusal is a finding about this transform, not a blocked category
    /// (Issue #200). The ladder falls through to the core prune, which converts,
    /// folds or approximates the same target.
    #[test]
    fn an_aggregate_target_is_a_finding_about_the_collapse_not_a_category() {
        let incumbent = creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_max", 0.0, Some("MAXIMUM")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("input-0", "h_max", 1.0),
                synapse("h1", "h_max", 1.0),
                synapse("h_max", "output-0", 1.0),
            ],
        );
        let err = collapse_identity(&incumbent, "h1", CollapseOptions::default())
            .expect_err("the exact collapse cannot bypass into an aggregate");
        assert!(matches!(err, CollapseSkip::AggregateTarget { .. }), "{err}");
        assert_eq!(err.blocked_reason(), BlockedReason::Other);
        assert!(
            !err.blocked_reason().is_retired(),
            "a live code, never the retired `aggregate-squash`"
        );
        assert_eq!(
            err.to_string(),
            "aggregate target `h_max` (`MAXIMUM`); skipped"
        );
    }

    /// Issue #304, superseded by core's no-new-exact-zero invariant (#908,
    /// #909): a bypass product that is exactly ±0.0 — a zero incoming weight, a
    /// zero outgoing weight, an f64 underflow, or signed zero — is refused by
    /// the shared target transform rather than emitted and pruned afterwards.
    /// The same pair with a non-zero weight collapses, so only the zero
    /// product is what refuses it.
    #[test]
    fn zero_bypass_products_are_refused_not_emitted() {
        let build = |w_in: f64, w_out: f64| {
            creature(
                2,
                1,
                vec![
                    neuron("hidden", "h1", 0.5, Some("IDENTITY")),
                    neuron("hidden", "h2", 0.25, Some("IDENTITY")),
                    neuron("output", "output-0", 0.0, Some("IDENTITY")),
                ],
                vec![
                    synapse("input-0", "h1", w_in),
                    synapse("h1", "h2", w_out),
                    synapse("input-1", "h2", 1.0),
                    synapse("h2", "output-0", 1.0),
                ],
            )
        };
        let cases: Vec<(f64, f64)> = vec![
            (0.0, 2.0),       // zero incoming weight
            (-0.0, 2.0),      // signed zero incoming weight
            (1e-200, 1e-200), // f64 underflow of the product
            (2.0, 0.0),       // zero outgoing weight
        ];
        for (w_in, w_out) in cases {
            let err = collapse_identity(&build(w_in, w_out), "h1", CollapseOptions::default())
                .expect_err("a zero bypass product is refused");
            assert!(matches!(err, CollapseSkip::Invalid(_)), "{err}");
            assert_eq!(
                err.to_string(),
                "candidate failed creature.validate(): bypass would create an exact-zero \
                 edge input-0 -> h2",
                "w_in={w_in} w_out={w_out}"
            );
            assert_eq!(err.blocked_reason(), BlockedReason::ValidationFailed);
        }
        // Positive control: the same shape with a non-zero product collapses.
        let ok = collapse_identity(&build(3.0, 2.0), "h1", CollapseOptions::default())
            .expect("a non-zero bypass collapses");
        assert_eq!(weight(&ok.creature, "input-0", "h2"), 6.0);
        assert_eq!(ok.removed_zero_edges, 0);
    }

    /// Issue #304, the keep side of the shared rule: a zero edge that is the
    /// only inbound of an output is structural — cleanup would have to feed
    /// it again — so the finalisation must keep it, and the report must say
    /// nothing was removed. The zero edge pre-dates the collapse (the target
    /// transform now refuses to create one).
    #[test]
    fn an_outputs_structural_inbound_zero_is_kept() {
        let parent = creature(
            2,
            2,
            vec![
                neuron("hidden", "h1", 0.5, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
                neuron("output", "output-1", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("h1", "output-0", 2.0),
                synapse("input-1", "output-1", 0.0),
            ],
        );
        let result = collapse_identity(&parent, "h1", CollapseOptions::default())
            .expect("the collapse builds");
        assert_eq!(result.removed_zero_edges, 0);
        assert_eq!(
            result
                .creature
                .synapses
                .iter()
                .filter(|syn| syn.weight == 0.0)
                .count(),
            1,
            "{:?}",
            result.creature.synapses
        );
        assert_eq!(weight(&result.creature, "input-0", "output-0"), 2.0);
        // Predictions unchanged either way: the edge reads zero on every record.
        let outputs = |c: &CreatureExport| {
            let mut net = compile_creature(c).unwrap();
            [-1.0f32, 0.0, 1.0]
                .iter()
                .map(|&x| net.activate(&[x, x], 1))
                .collect::<Vec<_>>()
        };
        let (before, after) = (outputs(&parent), outputs(&result.creature));
        for (i, (b, a)) in before.iter().zip(&after).enumerate() {
            for (bv, av) in b.iter().zip(a) {
                assert!((bv - av).abs() < 1e-6, "record {i}: {bv} vs {av}");
            }
        }
    }

    /// Issue #304: a zero term that genuinely counts — a term a MINIMUM takes
    /// its least over — is the shared rule's to keep, not the transform's to drop. The
    /// finalisation is idempotent: a second pass removes nothing more.
    #[test]
    fn required_zero_roles_survive_and_the_prune_is_idempotent() {
        // h_relay collapses into the ordinary h_out; the MINIMUM sits on its
        // own branch with one zero term, which it takes its least over.
        let parent = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_relay", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_out", 0.5, Some("IDENTITY")),
                neuron("hidden", "h_min", 0.0, Some("MINIMUM")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_relay", 1.0),
                synapse("h_relay", "h_out", 2.0),
                synapse("input-0", "h_min", 0.0),
                synapse("h_out", "h_min", 1.0),
                synapse("h_out", "output-0", 1.0),
                synapse("h_min", "output-0", 1.0),
            ],
        );
        let result = collapse_identity(&parent, "h_relay", CollapseOptions::default())
            .expect("the collapse builds");
        // The zero term into the MINIMUM survives.
        let zero_into_min = result
            .creature
            .synapses
            .iter()
            .filter(|syn| syn.to_uuid == "h_min" && syn.weight == 0.0)
            .count();
        assert_eq!(zero_into_min, 1, "{:?}", result.creature.synapses);
        // Idempotence: a second finalisation pass removes nothing.
        let again = neat_core::prune_zero_weight_synapses(&result.creature);
        assert_eq!(again.removed_zero_synapses, 0);
    }

    /// A frozen IDENTITY neuron is the creature's own structure (Issue #328):
    /// the collapse that would delete it is refused as `frozen`, and the
    /// unmarked neuron collapses.
    #[test]
    fn a_frozen_identity_neuron_is_left_in_place_and_filed_as_frozen() {
        let mut incumbent = one_in_one_out(0.0, 2.0, 1.0);
        incumbent
            .neurons
            .iter_mut()
            .find(|n| n.uuid == "h1")
            .unwrap()
            .frozen = Some(true);
        let skip = collapse_identity(&incumbent, "h1", CollapseOptions::default())
            .expect_err("a frozen neuron is not collapsed");
        assert!(matches!(skip, CollapseSkip::Frozen(_)), "{skip}");
        assert_eq!(skip.blocked_reason(), BlockedReason::Frozen, "{skip}");

        let mut free = incumbent.clone();
        free.neurons
            .iter_mut()
            .find(|n| n.uuid == "h1")
            .unwrap()
            .frozen = None;
        let collapsed = collapse_identity(&free, "h1", CollapseOptions::default())
            .expect("the unmarked neuron collapses");
        assert!(collapsed.creature.neurons.iter().all(|n| n.uuid != "h1"));
    }

    #[test]
    fn non_identity_is_skipped() {
        let incumbent = creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("h1", "output-0", 1.0),
            ],
        );
        assert!(matches!(
            collapse_identity(&incumbent, "h1", CollapseOptions::default()),
            Err(CollapseSkip::NotIdentity { .. })
        ));
    }
}
