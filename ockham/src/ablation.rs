//! Structure snapshots and the thin adapter over core's canonical cleanup
//! (Issue #4, Issue #295).
//!
//! The mean-activation neuron and edge transforms this module used to own were
//! retired in Issue #182: the canonical rewrite engine lives in NEAT-AI-core
//! and Ockham reaches it through [`crate::prune`]. What is left here is what
//! the capabilities not yet migrated still share:
//!
//! - [`growth_units`] and [`StructureSnapshot`], the unitless cost proxy every
//!   candidate is measured by;
//! - `core_cleanup`, the one adapter over `neat_core::cleanup_creature_with`
//!   that the identity collapse ([`crate::collapse`]), the correlated merge
//!   ([`crate::merge`]) and the constant substitution ([`crate::substitute`])
//!   run after their own strategy rewrite. Ockham owns no cleanup rules: dead
//!   structure, hidden neurons with nothing to sum, constant normalisation, `IF`
//!   repair and canonical order are all core's, and a creature core refuses
//!   fails closed with an error.
//!
//! Being exact grants nothing: the full-corpus scorer still decides.
//!
//! New rewrite semantics do not belong here. `docs/pruning-ownership.md` is the
//! checked-in contract: a change to what a prune *does* structurally belongs in
//! NEAT-AI-core.

use std::fmt;

use neat_core::{CleanupOptions, CreatureExport, IfRepair, cleanup_creature_with};
use serde::Serialize;

use crate::blocked::BlockedReason;

/// NEAT structural growth units: `hidden + synapses / 10`.
///
/// The scorer multiplies this by its `growthCost`; Ockham records the unitless
/// quantity so deltas are comparable without copying the scorer's cost knob.
pub fn growth_units(hidden_neurons: usize, synapses: usize) -> f64 {
    hidden_neurons as f64 + synapses as f64 / 10.0
}

/// Neuron/synapse counts and the unitless growth-cost proxy.
// `Deserialize` so a filed cleanup report can be read back (Issue #110).
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StructureSnapshot {
    /// Hidden neuron count.
    pub hidden_neurons: usize,
    /// Constant neuron count.
    pub constant_neurons: usize,
    /// Synapse count.
    pub synapses: usize,
    /// [`growth_units`].
    pub growth_units: f64,
}

impl StructureSnapshot {
    /// Snapshot of `creature`.
    pub fn of(creature: &CreatureExport) -> Self {
        let hidden_neurons = creature
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "hidden")
            .count();
        let constant_neurons = creature
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "constant")
            .count();
        Self {
            hidden_neurons,
            constant_neurons,
            synapses: creature.synapses.len(),
            growth_units: growth_units(hidden_neurons, creature.synapses.len()),
        }
    }
}

/// How faithful a rewrite was to the creature it started from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TransformClass {
    /// A statistic stood in for something the creature computed per record —
    /// a mean-activation fold, a fitted relation.
    Approximate,
    /// The candidate computes what the incumbent computed: only exact
    /// structural repair ran.
    #[default]
    Exact,
}

/// A neuron removed during the atomic transform.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RemovedNeuron {
    /// Neuron UUID.
    pub uuid: String,
    /// `hidden` or `constant`.
    pub neuron_type: String,
    /// Why it was removed.
    pub reason: &'static str,
}

/// Why a requested ablation was not emitted.
#[derive(Debug, Clone, PartialEq)]
pub enum AblationSkip {
    /// No listed neuron has this UUID.
    UnknownNeuron(String),
    /// Only hidden neurons are ablation targets.
    NotHidden {
        /// Requested UUID.
        uuid: String,
        /// Declared type.
        neuron_type: String,
    },
    /// Mean was NaN/Inf.
    NonFiniteMean(f64),
    /// Requested neuron uses an aggregate squash.
    AggregateNeuron {
        /// Neuron UUID.
        uuid: String,
        /// Squash name.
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
    /// No synapse joins this ordered pair on the incumbent (Issue #133).
    UnknownSynapse {
        /// Source UUID.
        from_uuid: String,
        /// Destination UUID.
        to_uuid: String,
    },
    /// Downstream target is an aggregate squash (bias fold is not a sum).
    AggregateTarget {
        /// Target UUID.
        uuid: String,
        /// Squash name.
        squash: String,
    },
    /// Hidden with no incoming synapses has an unknown squash.
    UnknownSquash {
        /// Neuron UUID.
        uuid: String,
        /// Declared squash (or empty).
        squash: String,
    },
    /// Final candidate failed `creature.validate()`.
    Invalid(String),
    /// A group cut was requested with no members (Issue #108).
    ///
    /// Named rather than silently returning the incumbent: a candidate that
    /// removes nothing would be scored, tie the baseline and be reported as a
    /// proposal the razor tried.
    EmptyGroup,
}

impl AblationSkip {
    /// The reason code this skip is counted under (Issue #103).
    ///
    /// Structured, never parsed back out of the message: the tally has to be
    /// deterministic, and a reason names the neuron it is about.
    pub fn blocked_reason(&self) -> BlockedReason {
        match self {
            Self::NonFiniteMean(_) => BlockedReason::MissingActivation,
            // Requests naming structure the incumbent does not carry, and
            // shapes this transform does not model. Not a topology the razor
            // cannot prune (Issue #192).
            //
            // An aggregate squash is one of those shapes since Issue #200: core
            // converts a target left holding one inward edge, folds one left
            // holding none into its bias, and otherwise drops the term as an
            // approximate transform the scorer judges. Ockham has no producer
            // of this enum left — `ablate_mean` went to core in #182 and the
            // cleanup went to core's `cleanup_creature_with` in #295, whose
            // failures reach a screen as the *calling* transform's skip — so
            // what this mapping has to get right is that an aggregate is a
            // finding about a transform, never a category: `aggregate-squash`
            // is retired.
            Self::AggregateNeuron { .. }
            | Self::AggregateTarget { .. }
            | Self::UnknownSquash { .. }
            | Self::UnknownNeuron(_)
            | Self::NotHidden { .. }
            | Self::TypedSynapse { .. }
            | Self::UnknownSynapse { .. }
            | Self::EmptyGroup => BlockedReason::Other,
            Self::Invalid(_) => BlockedReason::ValidationFailed,
        }
    }

    /// Whether a constant substitution is worth trying instead (Issue #103).
    ///
    /// True for the structural blocks — an aggregate target, an aggregate
    /// source, a typed edge — where the fold is impossible but the *edge* can
    /// be preserved. False where there was nothing to substitute in the first
    /// place (no neuron, no finite mean, no such edge) or where a candidate was
    /// built and rejected.
    pub fn substitution_may_help(&self) -> bool {
        matches!(
            self,
            Self::AggregateNeuron { .. }
                | Self::AggregateTarget { .. }
                | Self::UnknownSquash { .. }
                | Self::TypedSynapse { .. }
        )
    }
}

impl fmt::Display for AblationSkip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNeuron(u) => write!(f, "no neuron `{u}`"),
            Self::NotHidden { uuid, neuron_type } => {
                write!(f, "`{uuid}` is {neuron_type}, not hidden")
            }
            Self::NonFiniteMean(m) => write!(f, "non-finite mean {m}"),
            Self::AggregateNeuron { uuid, squash } => {
                write!(f, "`{uuid}` squash `{squash}` is aggregate; skipped")
            }
            Self::TypedSynapse {
                from_uuid,
                to_uuid,
                synapse_type,
            } => write!(
                f,
                "typed synapse `{from_uuid}`→`{to_uuid}` ({synapse_type}); skipped"
            ),
            Self::UnknownSynapse { from_uuid, to_uuid } => {
                write!(f, "no synapse `{from_uuid}`→`{to_uuid}`")
            }
            Self::AggregateTarget { uuid, squash } => {
                write!(f, "aggregate target `{uuid}` (`{squash}`); skipped")
            }
            Self::UnknownSquash { uuid, squash } => {
                write!(f, "`{uuid}` squash `{squash}` is unknown; skipped")
            }
            Self::Invalid(m) => write!(f, "candidate failed creature.validate(): {m}"),
            Self::EmptyGroup => write!(f, "group cut requested with no members"),
        }
    }
}

/// Why [`core_cleanup`] refused a creature. Both variants carry the full message.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum CleanupRefusal {
    /// Core would break a frozen neuron or synapse (Issue #328): the creature's
    /// own mark, not a rewrite-engine defect.
    Frozen(String),
    /// Any other refusal, or a removed neuron this adapter cannot type.
    Refused(String),
}

impl fmt::Display for CleanupRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Frozen(m) | Self::Refused(m) => f.write_str(m),
        }
    }
}

/// Run core's canonical cleanup over `working` and report what it did.
///
/// `splice_identity: false` keeps candidate selection Ockham's: the cleanup
/// never collapses an `IDENTITY` neuron other than the strategy's own candidate.
/// `IfRepair::Rewrite` is the policy both core pruning entry points use.
///
/// Fails loud: a creature core refuses, or a removed neuron this adapter cannot
/// type, is an `Err` and leaves `working` unchanged. Records come back removed,
/// then folded, then merged.
pub(crate) fn core_cleanup(
    working: &mut CreatureExport,
) -> Result<Vec<RemovedNeuron>, CleanupRefusal> {
    let options = CleanupOptions {
        if_repair: IfRepair::Rewrite,
        splice_identity: false,
    };
    let outcome = cleanup_creature_with(working, options).map_err(|e| {
        let message = format!("core cleanup refused the creature: {e}");
        match e {
            neat_core::CleanupError::FrozenTopology(_) => CleanupRefusal::Frozen(message),
            _ => CleanupRefusal::Refused(message),
        }
    })?;
    let mut records = Vec::with_capacity(
        outcome.removed_neurons.len()
            + outcome.folded_neurons.len()
            + outcome.merged_constants.len(),
    );
    for uuid in &outcome.removed_neurons {
        let neuron_type = working
            .neurons
            .iter()
            .find(|n| &n.uuid == uuid)
            .map(|n| n.neuron_type.clone())
            .ok_or_else(|| {
                CleanupRefusal::Refused(format!(
                    "core cleanup removed `{uuid}`, which the creature does not list"
                ))
            })?;
        records.push(RemovedNeuron {
            uuid: uuid.clone(),
            neuron_type,
            reason: "no-outgoing",
        });
    }
    for uuid in &outcome.folded_neurons {
        records.push(RemovedNeuron {
            uuid: uuid.clone(),
            neuron_type: "hidden".into(),
            reason: "no-incoming",
        });
    }
    for uuid in &outcome.merged_constants {
        records.push(RemovedNeuron {
            uuid: uuid.clone(),
            neuron_type: "constant".into(),
            reason: "constant-merge",
        });
    }
    *working = outcome.creature;
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{creature, neuron, synapse};
    use crate::incumbent::validate_creature;
    use neat_core::compile_creature;

    /// The folded constants come back through an `f32` activation, so the
    /// tolerance is `f32`-sized rather than the `f64` one exact arithmetic
    /// would use.
    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
    }

    /// input → h_up → h_leaf → output, plus input → h_keep → output.
    fn chain_plus_keep() -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "h_up", 0.1, Some("IDENTITY")),
                neuron("hidden", "h_leaf", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_keep", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_up", 1.0),
                synapse("h_up", "h_leaf", 1.0),
                synapse("h_leaf", "output-0", 2.0),
                synapse("input-0", "h_keep", 1.0),
                synapse("h_keep", "output-0", 1.0),
            ],
        )
    }

    #[test]
    fn growth_units_count_hidden_neurons_plus_a_tenth_of_the_synapses() {
        assert!(close(growth_units(3, 5), 3.5));
        let snapshot = StructureSnapshot::of(&chain_plus_keep());
        assert_eq!(snapshot.hidden_neurons, 3);
        assert_eq!(snapshot.constant_neurons, 0);
        assert_eq!(snapshot.synapses, 5);
        assert!(close(snapshot.growth_units, 3.5));
    }

    #[test]
    fn core_cleanup_strips_a_chain_that_reaches_no_output() {
        // Dropping the leaf's only outgoing edge strands the leaf, and
        // stranding the leaf strands `h_up` behind it.
        let mut working = chain_plus_keep();
        working
            .synapses
            .retain(|s| !(s.from_uuid == "h_leaf" && s.to_uuid == "output-0"));
        let removed = core_cleanup(&mut working).unwrap();
        let mut gone: Vec<(&str, &str, &str)> = removed
            .iter()
            .map(|n| (n.uuid.as_str(), n.neuron_type.as_str(), n.reason))
            .collect();
        gone.sort();
        assert_eq!(
            gone,
            vec![
                ("h_leaf", "hidden", "no-outgoing"),
                ("h_up", "hidden", "no-outgoing")
            ],
            "{gone:?}"
        );
        let mut kept: Vec<&str> = working.neurons.iter().map(|n| n.uuid.as_str()).collect();
        kept.sort();
        assert!(
            kept.contains(&"h_keep") && kept.contains(&"output-0"),
            "{kept:?}"
        );
        assert!(
            !kept.contains(&"h_up") && !kept.contains(&"h_leaf"),
            "{kept:?}"
        );
        validate_creature(&working).unwrap();
    }

    #[test]
    fn core_cleanup_folds_a_hidden_neuron_left_with_nothing_to_sum() {
        // `h_up` has no incoming edge, so it activates to IDENTITY(0.1) on
        // every record and that constant belongs in what reads it.
        let mut working = chain_plus_keep();
        working.synapses.retain(|s| s.to_uuid != "h_up");
        let before = working.clone();
        let hidden_before = StructureSnapshot::of(&before).hidden_neurons;
        let removed = core_cleanup(&mut working).unwrap();
        assert!(
            removed.iter().any(|n| n.uuid == "h_up"
                && n.reason == "no-incoming"
                && n.neuron_type == "hidden"),
            "{removed:?}"
        );
        assert!(StructureSnapshot::of(&working).hidden_neurons < hidden_before);
        let mut a = compile_creature(&before).unwrap();
        let mut b = compile_creature(&working).unwrap();
        for x in [-1.5_f32, 0.0, 0.7, 3.0] {
            let want = f64::from(a.activate(&[x], 1)[0]);
            let got = f64::from(b.activate(&[x], 1)[0]);
            assert!(close(want, got), "x={x}: {want} vs {got}");
        }
        validate_creature(&working).unwrap();
    }

    #[test]
    fn core_cleanup_records_surplus_constants_core_merges() {
        // Four constants (bias 1.0) feed the output with weights summing to
        // 1.0; core caps support constants, so at least one must merge away.
        let constants = ["c0", "c1", "c2", "c3"];
        let mut neurons = vec![neuron("output", "output-0", 0.0, Some("IDENTITY"))];
        let mut synapses = vec![synapse("input-0", "output-0", 1.0)];
        for (c, w) in constants.iter().zip([0.1, 0.2, 0.3, 0.4]) {
            neurons.push(neuron("constant", c, 1.0, None));
            synapses.push(synapse(c, "output-0", w));
        }
        let mut working = creature(1, 1, neurons, synapses);
        let removed = core_cleanup(&mut working).unwrap();
        let merged: Vec<&RemovedNeuron> = removed
            .iter()
            .filter(|n| n.reason == "constant-merge")
            .collect();
        assert!(!merged.is_empty(), "{removed:?}");
        for record in &merged {
            assert_eq!(record.neuron_type, "constant", "{record:?}");
            assert!(
                !working.neurons.iter().any(|n| n.uuid == record.uuid),
                "{} still present",
                record.uuid
            );
        }
        let constants_left = working
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "constant")
            .count();
        assert!(constants_left <= 3, "{constants_left} constants left");
        let mut b = compile_creature(&working).unwrap();
        for x in [-1.5_f32, 0.0, 0.7, 3.0] {
            let want = f64::from(x) + 1.0;
            let got = f64::from(b.activate(&[x], 1)[0]);
            assert!((got - want).abs() < 1e-5, "x={x}: {got} vs {want}");
        }
        validate_creature(&working).unwrap();
    }

    #[test]
    fn core_cleanup_fails_loud_on_a_creature_core_refuses() {
        let mut working = chain_plus_keep();
        working.synapses.push(synapse("h_keep", "ghost", 1.0));
        let before = working.clone();
        let err = core_cleanup(&mut working).unwrap_err();
        assert!(err.to_string().contains("ghost"), "{err}");
        assert_eq!(
            working, before,
            "a refused cleanup leaves the creature as it was"
        );
    }

    #[test]
    fn every_skip_names_the_structure_it_is_about() {
        let skip = AblationSkip::AggregateTarget {
            uuid: "h_max".into(),
            squash: "MAXIMUM".into(),
        };
        // The message still names the aggregate; the *code* is `other` since
        // Issue #200, because core converts, folds or approximates that target
        // rather than refusing it.
        assert_eq!(skip.blocked_reason(), BlockedReason::Other);
        assert_eq!(
            skip.to_string(),
            "aggregate target `h_max` (`MAXIMUM`); skipped"
        );
        let skip = AblationSkip::UnknownNeuron("nope".into());
        assert_eq!(skip.blocked_reason(), BlockedReason::Other);
        assert_eq!(skip.to_string(), "no neuron `nope`");
    }
}
