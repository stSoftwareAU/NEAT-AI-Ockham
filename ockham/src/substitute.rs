//! Constant substitution — a candidate for the blocked majority (Issue #103).
//!
//! [`crate::prune::prune_hidden_neuron`] removes a hidden neuron and folds its
//! mean activation into every downstream **bias**. That only stands in for the
//! removal where the target sums its inputs: an aggregate target (`IF`,
//! `MINIMUM`, `MAXIMUM`, …) does not, so the core engine names it on
//! [`crate::prune::PruneDetail::uncompensated`] and the candidate simply loses
//! the term. That is the structure a forest-heavy creature is mostly made of.
//!
//! This module tests them. The substitution keeps the **edge** and replaces the
//! **source**: the hidden neuron becomes a `constant` neuron emitting its
//! measured mean, its incoming synapses go, and its outgoing synapses still
//! carry the constant to every target. Core's cleanup (Issue #295) then
//! normalises the constant to bias 1 and moves the mean into its outward
//! weights, so the contribution `mean × weight` reaches each target unchanged
//! (the weights themselves are not untouched).
//!
//! ```text
//! before:  x → h(TANH) --condition--> IF → output
//! after:        c=mean(h) --condition--> IF → output      (x's branch cascades away)
//! then:    core resolves the IF to the branch the mean selects (IDENTITY)
//! ```
//!
//! Two things follow, and they are why this is safe where the bias fold is not:
//!
//! - an aggregate target such as `MAXIMUM` still reads a value on the same synapse
//!   where the edge remains, so it keeps the same arity;
//! - where the constant is an `IF`'s **condition**, the creature now decides it,
//!   so core rewrites that `IF` exactly into an `IDENTITY` over the branch the
//!   mean selects (mean > 0 keeps the positive branch); the constant and the
//!   condition edge go with the other branch. That resolution is exact, so the
//!   approximation is still just the razor's — *this neuron's output is close
//!   enough to its mean* — and no worse.
//!
//! It is still only a **proposal**. The candidate faces `creature.validate()`,
//! the sampled screen and the authoritative full scorer like any other, and the
//! scorer alone decides whether the structure it removes was earning its keep.

use std::fmt;

use neat_core::CreatureExport;

use crate::ablation::{CleanupRefusal, RemovedNeuron, StructureSnapshot, core_cleanup};
use crate::blocked::BlockedReason;
use crate::fixtures::sort_synapses_canonically;
use crate::incumbent::validate_creature;

/// Why a requested constant substitution was not emitted.
#[derive(Debug, Clone, PartialEq)]
pub enum SubstitutionSkip {
    /// No listed neuron has this UUID.
    UnknownNeuron(String),
    /// Only hidden neurons are substitution targets.
    NotHidden {
        /// Requested UUID.
        uuid: String,
        /// Declared type.
        neuron_type: String,
    },
    /// Mean was NaN/Inf, so there is no value to emit.
    NonFiniteMean(f64),
    /// The neuron feeds nothing, so a constant in its place would be dead
    /// weight NEAT-AI-core rejects (rule 16).
    NoOutgoing(String),
    /// The substitution would break a frozen neuron or synapse (Issue #328).
    Frozen(String),
    /// Final candidate failed `creature.validate()`.
    Invalid(String),
}

impl SubstitutionSkip {
    /// The reason code this skip is counted under (Issue #103).
    pub fn blocked_reason(&self) -> BlockedReason {
        match self {
            // A request naming a neuron the incumbent does not carry as a
            // hidden unit is a caller defect to report, not a topology the
            // razor could build a path for (Issue #192).
            Self::UnknownNeuron(_) | Self::NotHidden { .. } => BlockedReason::Other,
            Self::NonFiniteMean(_) => BlockedReason::MissingActivation,
            Self::NoOutgoing(_) => BlockedReason::NoOutputPath,
            Self::Frozen(_) => BlockedReason::Frozen,
            Self::Invalid(_) => BlockedReason::ValidationFailed,
        }
    }
}

impl From<CleanupRefusal> for SubstitutionSkip {
    fn from(refusal: CleanupRefusal) -> Self {
        match refusal {
            CleanupRefusal::Frozen(m) => Self::Frozen(m),
            CleanupRefusal::Refused(m) => Self::Invalid(m),
        }
    }
}

impl fmt::Display for SubstitutionSkip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNeuron(u) => write!(f, "no neuron `{u}`"),
            Self::NotHidden { uuid, neuron_type } => {
                write!(f, "`{uuid}` is {neuron_type}, not hidden")
            }
            Self::NonFiniteMean(m) => write!(f, "non-finite mean {m}"),
            Self::NoOutgoing(u) => {
                write!(f, "`{u}` feeds nothing; a constant there is dead weight")
            }
            Self::Frozen(m) => write!(f, "frozen, left in place: {m}"),
            Self::Invalid(m) => write!(f, "candidate failed creature.validate(): {m}"),
        }
    }
}

/// One emitted constant-substitution candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstantSubstitution {
    /// Hidden neuron that became a constant.
    pub uuid: String,
    /// Mean the constant emits.
    pub mean: f64,
    /// Neurons core's cleanup removed or folded once they fed nothing.
    pub removed_neurons: Vec<RemovedNeuron>,
    /// Structure before the transform.
    pub before: StructureSnapshot,
    /// Structure after the transform.
    pub after: StructureSnapshot,
    /// Validated candidate creature.
    pub creature: CreatureExport,
}

/// Replace hidden neuron `uuid` with a constant emitting `mean`.
///
/// The incoming half of the neuron is deleted and whatever upstream structure
/// that leaves feeding nothing cascades away with it; the outgoing half
/// keeps its roles and the constant's contribution `mean × weight` reaches
/// each target unchanged (core's cleanup may rewrite the constant to bias 1
/// with the mean in its outward weights). The incumbent is never mutated.
pub fn substitute_constant(
    incumbent: &CreatureExport,
    uuid: &str,
    mean: f64,
) -> Result<ConstantSubstitution, SubstitutionSkip> {
    if !mean.is_finite() {
        return Err(SubstitutionSkip::NonFiniteMean(mean));
    }
    let requested = incumbent
        .neurons
        .iter()
        .position(|n| n.uuid == uuid)
        .ok_or_else(|| SubstitutionSkip::UnknownNeuron(uuid.to_string()))?;
    if incumbent.neurons[requested].neuron_type != "hidden" {
        return Err(SubstitutionSkip::NotHidden {
            uuid: uuid.to_string(),
            neuron_type: incumbent.neurons[requested].neuron_type.clone(),
        });
    }
    if !incumbent.synapses.iter().any(|s| s.from_uuid == uuid) {
        return Err(SubstitutionSkip::NoOutgoing(uuid.to_string()));
    }

    let before = StructureSnapshot::of(incumbent);
    let mut working = neat_core::substitute_constant_target(incumbent, uuid, mean).map_err(
        |error| match error {
            frozen @ neat_core::TargetTransformError::FrozenTopology(_) => {
                SubstitutionSkip::Frozen(frozen.to_string())
            }
            other => SubstitutionSkip::Invalid(other.to_string()),
        },
    )?;

    let removed_neurons = core_cleanup(&mut working)?;
    sort_synapses_canonically(&mut working);
    validate_creature(&working).map_err(|e| SubstitutionSkip::Invalid(e.to_string()))?;

    let after = StructureSnapshot::of(&working);
    Ok(ConstantSubstitution {
        uuid: uuid.to_string(),
        mean,
        removed_neurons,
        before,
        after,
        creature: working,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{creature, neuron, synapse, typed_synapse};
    use crate::prune::prune_hidden_neuron;
    use neat_core::compile_creature;

    /// `h_cond` feeds an `IF` neuron through a typed `condition` synapse, and
    /// `h_if` is the aggregate itself: the two shapes a bias fold cannot stand
    /// in for, and the bulk of a forest-heavy creature.
    fn typed_if_fixture() -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "h_cond", 0.25, Some("IDENTITY")),
                neuron("hidden", "h_if", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_cond", 1.0),
                typed_synapse("h_cond", "h_if", 1.0, "condition"),
                typed_synapse("input-0", "h_if", 1.0, "positive"),
                typed_synapse("input-0", "h_if", -1.0, "negative"),
                synapse("h_if", "output-0", 1.0),
            ],
        )
    }

    /// `h_src` is a genuine constant: `IDENTITY(1.5 + 0 * x)`.
    fn constant_source_fixture() -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "h_src", 1.5, Some("IDENTITY")),
                neuron("hidden", "h_max", 0.0, Some("MAXIMUM")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_src", 0.0),
                synapse("h_src", "h_max", 1.0),
                synapse("input-0", "h_max", 1.0),
                synapse("h_max", "output-0", 1.0),
            ],
        )
    }

    fn outputs(creature: &CreatureExport, xs: &[f32]) -> Vec<f32> {
        let mut net = compile_creature(creature).unwrap();
        xs.iter().map(|&x| net.activate(&[x], 1)[0]).collect()
    }

    /// The point of the whole exercise: the substitution keeps the **edge**
    /// the prune removes, so a role-carrying neuron has a second candidate the
    /// scorer can weigh against losing its structure entirely.
    #[test]
    fn substitution_characterisation_keeps_metadata_and_drops_memetic() {
        let mut parent = typed_if_fixture();
        parent.memetic =
            Some(serde_json::from_value(serde_json::json!({"biases":{},"weights":{}})).unwrap());
        let saved = parent.clone();
        let result = substitute_constant(&parent, "h_cond", 0.5).unwrap();
        assert_eq!(parent, saved);
        assert!(result.creature.memetic.is_none());
        assert_eq!(result.creature.semantic_version, saved.semantic_version);
        assert_eq!(result.creature.forward_only, saved.forward_only);
        assert_eq!(
            outputs(&result.creature, &[-1.0, 0.0, 1.0]),
            vec![-1.0, 0.0, 1.0]
        );
    }

    #[test]
    fn a_typed_edge_the_prune_removes_can_substitute_a_constant_instead() {
        let incumbent = typed_if_fixture();
        validate_creature(&incumbent).expect("fixture is a valid incumbent");
        let pruned = prune_hidden_neuron(&incumbent, "h_cond", Some(0.5), None)
            .expect("the shared engine rewrites a typed role rather than refusing it");
        assert!(
            pruned.creature.neurons.iter().all(|n| n.uuid != "h_cond"),
            "the prune removes the neuron and the role with it"
        );

        let result = substitute_constant(&incumbent, "h_cond", 0.5).expect("substitution");
        validate_creature(&result.creature).expect("candidate must validate");
        assert_eq!(incumbent, typed_if_fixture(), "incumbent must be untouched");

        // Core resolves an IF whose condition the substitution made constant.
        let xs = [-2.0f32, -0.5, 0.0, 0.75, 3.0];
        for (x, got) in xs.iter().zip(outputs(&result.creature, &xs)) {
            assert!(
                (got - x).abs() < 1e-6,
                "x={x}: the positive branch yields the input, got {got}"
            );
        }
        assert!(
            result.removed_neurons.iter().any(|n| n.uuid == "h_cond"),
            "h_cond goes with the condition edge: {:?}",
            result.removed_neurons
        );
        assert!(
            result
                .creature
                .synapses
                .iter()
                .all(|s| s.to_uuid != "h_cond"),
            "the incoming half is what the substitution removes"
        );
        assert!(result.after.hidden_neurons < result.before.hidden_neurons);
    }

    /// The aggregate neuron itself — the dominant blocked category — is
    /// proposable too, and its now-dead upstream cascades away.
    #[test]
    fn the_aggregate_neuron_itself_substitutes_and_its_upstream_cascades() {
        let incumbent = typed_if_fixture();
        assert!(
            prune_hidden_neuron(&incumbent, "h_if", Some(0.5), None).is_ok(),
            "the shared engine builds a candidate for an aggregate neuron too"
        );

        let result = substitute_constant(&incumbent, "h_if", -0.75).expect("substitution");
        validate_creature(&result.creature).expect("candidate must validate");
        assert!(
            result
                .removed_neurons
                .iter()
                .any(|n| n.uuid == "h_cond" && n.reason == "no-outgoing"),
            "h_cond fed only the IF neuron: {:?}",
            result.removed_neurons
        );
        assert_eq!(
            result.after.hidden_neurons, 0,
            "both hidden neurons are gone; one constant is left"
        );
    }

    /// Exactness where it is checkable: a neuron whose activation really is
    /// constant substitutes with no change to any output.
    #[test]
    fn substituting_a_genuinely_constant_neuron_preserves_every_output() {
        let incumbent = constant_source_fixture();
        validate_creature(&incumbent).unwrap();
        let xs = [0.0f32, 1.0, -2.5, 3.25];
        let before = outputs(&incumbent, &xs);
        let result = substitute_constant(&incumbent, "h_src", 1.5).expect("substitution");
        let after = outputs(&result.creature, &xs);
        for (x, (a, b)) in xs.iter().zip(before.iter().zip(after.iter())) {
            assert!(
                (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1.0),
                "x={x}: {a} vs {b}"
            );
        }
    }

    /// Rule 11 — every constant precedes every hidden neuron — must hold after
    /// the move, whatever the neuron's position was before it.
    #[test]
    fn the_substituted_constant_is_ordered_ahead_of_every_hidden_neuron() {
        let incumbent = constant_source_fixture();
        let result = substitute_constant(&incumbent, "h_max", 0.5).expect("substitution");
        let types: Vec<&str> = result
            .creature
            .neurons
            .iter()
            .map(|n| n.neuron_type.as_str())
            .collect();
        assert_eq!(
            types,
            vec!["constant", "output"],
            "h_src fed only h_max, so it cascades away: {types:?}"
        );
        validate_creature(&result.creature).unwrap();
    }

    /// A frozen neuron is the creature's own structure (Issue #328): the
    /// substitution that would replace it is refused as `frozen`, and the
    /// unmarked neuron substitutes.
    #[test]
    fn a_frozen_neuron_is_not_substituted_and_is_filed_as_frozen() {
        let mut incumbent = constant_source_fixture();
        incumbent
            .neurons
            .iter_mut()
            .find(|n| n.uuid == "h_src")
            .unwrap()
            .frozen = Some(true);
        let skip = substitute_constant(&incumbent, "h_src", 1.5)
            .expect_err("a frozen neuron is not replaced");
        assert!(matches!(skip, SubstitutionSkip::Frozen(_)), "{skip}");
        assert_eq!(skip.blocked_reason(), BlockedReason::Frozen, "{skip}");

        let free = constant_source_fixture();
        substitute_constant(&free, "h_src", 1.5).expect("the unmarked neuron substitutes");
    }

    #[test]
    fn a_non_finite_mean_is_a_missing_activation_skip() {
        let incumbent = typed_if_fixture();
        let err = substitute_constant(&incumbent, "h_cond", f64::NAN).unwrap_err();
        assert!(matches!(err, SubstitutionSkip::NonFiniteMean(_)), "{err}");
        assert_eq!(err.blocked_reason(), BlockedReason::MissingActivation);
    }

    #[test]
    fn an_unknown_or_non_hidden_neuron_is_a_reported_defect() {
        let incumbent = typed_if_fixture();
        let err = substitute_constant(&incumbent, "nope", 0.5).unwrap_err();
        assert!(matches!(err, SubstitutionSkip::UnknownNeuron(_)), "{err}");
        assert_eq!(err.blocked_reason(), BlockedReason::Other);
        let err = substitute_constant(&incumbent, "output-0", 0.5).unwrap_err();
        assert!(matches!(err, SubstitutionSkip::NotHidden { .. }), "{err}");
        assert_eq!(err.blocked_reason(), BlockedReason::Other);
    }

    /// A constant that feeds nothing is dead weight NEAT-AI-core rejects, so
    /// the substitution refuses to build one rather than emitting a candidate
    /// that cannot validate.
    #[test]
    fn a_neuron_that_feeds_nothing_is_refused_rather_than_emitted() {
        let mut incumbent = typed_if_fixture();
        incumbent.synapses.retain(|s| s.from_uuid != "h_cond");
        let err = substitute_constant(&incumbent, "h_cond", 0.5).unwrap_err();
        assert!(matches!(err, SubstitutionSkip::NoOutgoing(_)), "{err}");
        assert_eq!(err.blocked_reason(), BlockedReason::NoOutputPath);
    }

    /// Fail closed, loudly: a candidate NEAT-AI-core rejects is reported as a
    /// validation failure, never emitted as something to score.
    #[test]
    fn a_candidate_that_fails_validation_is_reported_not_emitted() {
        // Core repairs a role-short IF exactly, so use a defect it refuses: a
        // synapse from a neuron uuid that no neuron carries.
        let mut incumbent = typed_if_fixture();
        incumbent.synapses.push(synapse("ghost", "output-0", 1.0));
        let err = substitute_constant(&incumbent, "h_cond", 0.5).unwrap_err();
        assert!(matches!(err, SubstitutionSkip::Invalid(_)), "{err}");
        assert_eq!(err.blocked_reason(), BlockedReason::ValidationFailed);
        assert!(err.to_string().contains("ghost"), "{err}");
    }
}
