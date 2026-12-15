//! Exact zero-risk structural canonicalisation pre-pass (Issue #110, #295).
//!
//! Statistical screening spends scorer budget to *discover* whether a neuron
//! matters. Some structure can be proven not to matter without spending
//! anything, so this pass runs first and removes it. 🪒
//!
//! This module is a thin adapter over NEAT-AI-core. Core's
//! [`neat_core::compact_creature()`] in `Safe` mode owns every rewrite rule (and
//! its name, via [`neat_core::CompactRule::name`]); Ockham keeps no rule engine of its
//! own. What Ockham decides is only:
//!
//! * the fixed-point loop: core folds one identity relay per call, so the
//!   adapter calls it until it reports [`CompactOutcome::NoOp`], bounded by the
//!   structure it started with;
//! * the report: per-rule tallies, removed neurons and synapses, growth units;
//! * the adoption guards: a result that fails validation or *grows* the
//!   structure is discarded (see [`CleanupReport::retain_original`]), and the
//!   caller discards one whose score regresses (`run.rs`).
//!
//! The one rewrite that reads the corpus is the corpus-decided IF flatten
//! (Issue #302, [`flatten_corpus_decided`]): [`crate::corpus_if`] proves an IF
//! condition keeps one sign on every record and core's
//! `flatten_corpus_decided_ifs` owns the flatten itself.
//!
//! Nothing else here reads an activation statistic, a sampled score, or a threshold;
//! an approximate cut belongs in [`crate::ablation`], where the scorer decides.
//! Core's rewrites are algebraically exact, but they re-order `f32` arithmetic,
//! so outputs agree to rounding rather than bit for bit, which is why the run
//! still compares scores before adopting the result.
//!
//! # Determinism
//!
//! Core is deterministic and the adapter visits steps in order, so the same
//! incumbent always yields the same creature and the same report.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use neat_core::{
    CompactMode, CompactOptions, CompactOutcome, CorpusIfError, CreatureExport, StaticIfRewrite,
    SynapseType, compact_creature,
};
use serde::{Deserialize, Serialize};

use crate::ablation::{StructureSnapshot, growth_units};
use crate::corpus_if::CORPUS_IF_RULE;
use crate::fixtures::sort_synapses_canonically;
use crate::incumbent::validate_creature;

/// Rule name recorded for a removed synapse core does not attribute.
const UNATTRIBUTED: &str = "unattributed";

/// Why the pre-pass could not produce a canonicalised creature.
#[derive(Debug, Clone, PartialEq)]
pub enum CleanupError {
    /// The supplied creature failed `creature.validate()` before any rewrite.
    InvalidIncumbent(String),
    /// The compaction loop did not reach a fixed point within the structural bound.
    ///
    /// Every applied step removes structure, so this cannot happen unless a
    /// core rule is wrong; it is reported rather than looped on.
    NoFixedPoint {
        /// Passes completed before the bound was hit.
        passes: usize,
    },
    /// NEAT-AI-core refused the compaction; carries its message.
    Compact(String),
    /// NEAT-AI-core refused a corpus-decided IF flatten, or its result failed
    /// validation; carries the message. A refused proof is a bug, never skipped.
    CorpusIf(String),
}

impl fmt::Display for CleanupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIncumbent(m) => {
                write!(
                    f,
                    "incumbent failed creature.validate() before cleanup: {m}"
                )
            }
            Self::NoFixedPoint { passes } => write!(
                f,
                "exact cleanup did not reach a fixed point after {passes} pass(es)"
            ),
            Self::Compact(m) => write!(f, "core compaction failed: {m}"),
            Self::CorpusIf(m) => write!(f, "corpus-decided IF flatten failed: {m}"),
        }
    }
}

impl std::error::Error for CleanupError {}

/// A neuron the pre-pass removed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RemovedNeuron {
    /// Neuron UUID.
    pub uuid: String,
    /// `hidden` or `constant`.
    pub neuron_type: String,
    /// Core's [`neat_core::CompactRule::name`] for the step that removed it.
    pub rule: String,
}

/// A synapse the pre-pass removed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RemovedSynapse {
    /// Source UUID.
    pub from_uuid: String,
    /// Destination UUID.
    pub to_uuid: String,
    /// Weight it carried.
    pub weight: f64,
    /// Rule of the step that removed one of its endpoints, else `unattributed`.
    ///
    /// Core reports synapse counts per step, not which synapses went, so this
    /// is inferred from the input/output diff rather than reported by core.
    pub rule: String,
}

/// What one rule achieved over the whole pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuleTally {
    /// Core's [`neat_core::CompactRule::name`].
    pub rule: String,
    /// Rewrites applied.
    pub applications: usize,
    /// Neurons removed by it.
    pub neurons_removed: usize,
    /// Synapses removed by it. Signed: a fold can rewire a fan-in × fan-out
    /// neuron into more synapses than it removed while its growth units still
    /// fall.
    pub synapses_removed: i64,
    /// Growth units it saved.
    pub growth_units_saved: f64,
}

/// Deterministic record of one canonicalisation pre-pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanupReport {
    /// True when the creature changed.
    pub changed: bool,
    /// Core compaction calls, the last of which changed nothing.
    pub passes: usize,
    /// Structure before.
    pub before: StructureSnapshot,
    /// Structure after.
    pub after: StructureSnapshot,
    /// `before.growth_units - after.growth_units`.
    pub growth_units_saved: f64,
    /// Per-rule totals keyed by core's rule name, in first-application order.
    pub rules: Vec<RuleTally>,
    /// Every removed neuron, in removal order.
    pub removed_neurons: Vec<RemovedNeuron>,
    /// Every removed synapse, in input order.
    pub removed_synapses: Vec<RemovedSynapse>,
    /// Retained for report-schema stability. Core reports no declined
    /// rewrites, so this is always empty.
    pub collapse_skips: BTreeMap<String, usize>,
    /// Reasons a rewrite was discarded: the compacted creature in favour of the
    /// original, or a later corpus-decided IF flatten in favour of the
    /// canonical result.
    ///
    /// Empty when every rewrite was kept. A non-empty list is a finding, not a
    /// silence: the discarded rewrite and the reason are both recorded.
    pub rejected: Vec<String>,
}

impl CleanupReport {
    /// One-line summary for the run log.
    pub fn summary(&self) -> String {
        if !self.changed {
            return "exact cleanup: nothing to remove (already canonical)".to_string();
        }
        let rules = self
            .rules
            .iter()
            .map(|r| format!("{} ×{}", r.rule, r.applications))
            .collect::<Vec<_>>()
            .join(" · ");
        format!(
            "exact cleanup: hidden {} → {}, synapses {} → {}, growth units saved {:.1} \
             in {} pass(es) [{rules}]",
            self.before.hidden_neurons,
            self.after.hidden_neurons,
            self.before.synapses,
            self.after.synapses,
            self.growth_units_saved,
            self.passes,
        )
    }

    /// Hidden neurons removed by the pre-pass.
    pub fn hidden_removed(&self) -> usize {
        self.before
            .hidden_neurons
            .saturating_sub(self.after.hidden_neurons)
    }

    /// Synapses removed by the pre-pass, signed like [`RuleTally::synapses_removed`].
    pub fn synapses_removed(&self) -> i64 {
        self.before.synapses as i64 - self.after.synapses as i64
    }

    /// Record that the original creature was kept, and why.
    ///
    /// Resets the report to "nothing changed" so it matches what was adopted,
    /// and keeps `reason` in [`Self::rejected`].
    pub fn retain_original(&mut self, reason: String) {
        self.changed = false;
        self.after = self.before.clone();
        self.growth_units_saved = 0.0;
        self.rules.clear();
        self.removed_neurons.clear();
        self.removed_synapses.clear();
        self.rejected.push(reason);
    }

    /// Fold one step's contribution into the per-rule totals.
    ///
    /// Growth units come from [`rule_growth_units`], which is linear in
    /// `(hidden, synapses)`, so the per-rule figures sum to the pass total.
    fn tally(
        &mut self,
        rule: &str,
        neurons_removed: usize,
        hidden_removed: usize,
        synapses_removed: i64,
    ) {
        let saved = rule_growth_units(hidden_removed, synapses_removed);
        if let Some(t) = self.rules.iter_mut().find(|t| t.rule == rule) {
            t.applications += 1;
            t.neurons_removed += neurons_removed;
            t.synapses_removed += synapses_removed;
            t.growth_units_saved += saved;
            return;
        }
        self.rules.push(RuleTally {
            rule: rule.to_string(),
            applications: 1,
            neurons_removed,
            synapses_removed,
            growth_units_saved: saved,
        });
    }
}

/// Growth units saved by removing `hidden` hidden neurons and `synapses`
/// synapses, signed so an added synapse subtracts.
///
/// Composed from [`crate::ablation::growth_units`] rather than restating its
/// formula: it is linear in both terms, so a signed synapse delta is the
/// difference of two calls and the cost model stays in one place.
fn rule_growth_units(hidden: usize, synapses: i64) -> f64 {
    growth_units(hidden, synapses.max(0) as usize)
        - growth_units(0, synapses.min(0).unsigned_abs() as usize)
}

/// The canonicalised creature and the report that explains it.
#[derive(Debug, Clone)]
pub struct Canonicalisation {
    /// Validated, canonicalised creature. Identical to the input when the
    /// report says nothing changed.
    pub creature: CreatureExport,
    /// What was removed and why.
    pub report: CleanupReport,
}

/// Compact `incumbent` with core's `Safe` pass, repeated to a fixed point.
///
/// Returns the canonicalised creature and a deterministic report of what was
/// removed. `incumbent` itself is never modified. When the result fails
/// validation or would grow the structure, the original is returned unchanged
/// and the reason is recorded in [`CleanupReport::rejected`].
///
/// # Errors
///
/// Fails when the supplied creature is already invalid, when core refuses the
/// compaction, or when the loop does not settle within the structural bound.
pub fn canonicalise(incumbent: &CreatureExport) -> Result<Canonicalisation, CleanupError> {
    validate_creature(incumbent).map_err(|e| CleanupError::InvalidIncumbent(e.to_string()))?;
    let before = StructureSnapshot::of(incumbent);
    let mut report = CleanupReport {
        changed: false,
        passes: 0,
        before: before.clone(),
        after: before.clone(),
        growth_units_saved: 0.0,
        rules: Vec::new(),
        removed_neurons: Vec::new(),
        removed_synapses: Vec::new(),
        collapse_skips: BTreeMap::new(),
        rejected: Vec::new(),
    };

    // `feedback_loop: true` is the conservative choice: it keeps backward
    // synapses and guards the COMPLEMENT bypass.
    let options = CompactOptions {
        mode: CompactMode::Safe,
        feedback_loop: true,
    };
    // Types come from the supplied creature, not from `working`: core may
    // retype a hidden neuron (e.g. to `constant`) in one call and remove it in
    // the next, and it must still be counted and reported as hidden.
    let types: HashMap<&str, &str> = incumbent
        .neurons
        .iter()
        .map(|n| (n.uuid.as_str(), n.neuron_type.as_str()))
        .collect();
    let mut working = incumbent.clone();
    // Rule of the step that removed each neuron, for synapse attribution.
    let mut removed_by: HashMap<String, String> = HashMap::new();
    // Most steps remove structure, but core's simplifyLargeWeights rescales
    // without removing any, so this is only a generous bound; exceeding it
    // fails loud via `NoFixedPoint`.
    let bound = working.neurons.len() + working.synapses.len() + 2;
    loop {
        if report.passes >= bound {
            return Err(CleanupError::NoFixedPoint {
                passes: report.passes,
            });
        }
        report.passes += 1;
        let done = compact_creature(&working, &options)
            .map_err(|e| CleanupError::Compact(e.to_string()))?;
        if done.outcome == CompactOutcome::NoOp {
            break;
        }
        for step in &done.steps {
            let name = step.rule.name();
            let synapses = step.synapses_before as i64 - step.synapses_after as i64;
            let mut hidden = 0;
            let mut removed = 0;
            for uuid in &step.removed_neurons {
                // Core can create and remove intermediate constants within a
                // single call. They were never part of the incumbent, so they
                // must not be counted as removals from it.
                let Some(&neuron_type) = types.get(uuid.as_str()) else {
                    continue;
                };
                if removed_by.contains_key(uuid) {
                    continue;
                }
                hidden += usize::from(neuron_type == "hidden");
                removed += 1;
                report.removed_neurons.push(RemovedNeuron {
                    uuid: uuid.clone(),
                    neuron_type: neuron_type.to_string(),
                    rule: name.to_string(),
                });
                removed_by.insert(uuid.clone(), name.to_string());
            }
            report.tally(name, removed, hidden, synapses);
        }
        working = done.creature;
    }

    report.changed = !report.rules.is_empty();
    if !report.changed {
        return Ok(Canonicalisation {
            creature: incumbent.clone(),
            report,
        });
    }
    // The structure changed, so the parent's memetic identity would be a lie.
    working.memetic = None;
    sort_synapses_canonically(&mut working);
    if let Err(e) = validate_creature(&working) {
        report.retain_original(format!("compacted creature failed validation: {e}"));
        return Ok(Canonicalisation {
            creature: incumbent.clone(),
            report,
        });
    }
    report.after = StructureSnapshot::of(&working);
    report.growth_units_saved = report.before.growth_units - report.after.growth_units;
    if report.after.growth_units > report.before.growth_units {
        let reason = format!(
            "compacted creature grew the structure ({:.1} → {:.1} growth units)",
            report.before.growth_units, report.after.growth_units
        );
        report.retain_original(reason);
        return Ok(Canonicalisation {
            creature: incumbent.clone(),
            report,
        });
    }
    report.removed_synapses = removed_synapses(incumbent, &working, &removed_by);
    Ok(Canonicalisation {
        creature: working,
        report,
    })
}

/// Flatten the IFs `decided` proves on the corpus (Issue #302) through core's
/// `flatten_corpus_decided_ifs`, then fold the result into `done`'s report under
/// [`CORPUS_IF_RULE`].
///
/// `incumbent` is the creature `done` was canonicalised from; it supplies the
/// neuron types and the synapse diff. An empty `decided` returns `done`
/// unchanged. A result that would grow the structure is discarded: `done` is
/// kept and the reason is recorded in [`CleanupReport::rejected`].
///
/// A frozen refusal (Issue #328) is not an error. A decided IF that core refuses
/// because flattening it would break frozen topology is left in place and named
/// in [`CleanupReport::rejected`]; the others are still flattened. If none can
/// be, `done` is kept.
///
/// # Errors
///
/// Fails when core refuses the proof for any other reason, or the flattened
/// creature is invalid.
pub fn flatten_corpus_decided(
    done: Canonicalisation,
    incumbent: &CreatureExport,
    decided: &[StaticIfRewrite],
) -> Result<Canonicalisation, CleanupError> {
    if decided.is_empty() {
        return Ok(done);
    }
    let mut done = done;
    let (kept, outcome) =
        match neat_core::flatten_corpus_decided_ifs(&done.creature, decided, false) {
            Ok(outcome) => (decided.to_vec(), outcome),
            Err(CorpusIfError::FrozenTopology(_)) => {
                // Core refused the batch as a whole, so ask about each IF alone.
                let mut kept = Vec::new();
                for d in decided {
                    match neat_core::flatten_corpus_decided_ifs(
                        &done.creature,
                        std::slice::from_ref(d),
                        false,
                    ) {
                        Ok(_) => kept.push(d.clone()),
                        Err(CorpusIfError::FrozenTopology(e)) => {
                            done.report.rejected.push(format!(
                                "corpus-decided IF {} was left in place because flattening \
                                 it would break frozen topology: {e}",
                                d.uuid
                            ));
                        }
                        Err(other) => return Err(CleanupError::CorpusIf(other.to_string())),
                    }
                }
                let flattened = if kept.is_empty() {
                    None
                } else {
                    match neat_core::flatten_corpus_decided_ifs(&done.creature, &kept, false) {
                        Ok(outcome) => Some(outcome),
                        Err(CorpusIfError::FrozenTopology(_)) => None,
                        Err(other) => return Err(CleanupError::CorpusIf(other.to_string())),
                    }
                };
                match flattened {
                    Some(outcome) => (kept, outcome),
                    None => {
                        done.report.rejected.push(
                            "no corpus-decided IF could be flattened without breaking frozen \
                             topology; kept the canonical result"
                                .to_string(),
                        );
                        return Ok(done);
                    }
                }
            }
            Err(other) => return Err(CleanupError::CorpusIf(other.to_string())),
        };
    let mut working = outcome.creature;
    working.memetic = None;
    sort_synapses_canonically(&mut working);
    validate_creature(&working).map_err(|e| {
        CleanupError::CorpusIf(format!("flattened creature failed validation: {e}"))
    })?;
    let after = StructureSnapshot::of(&working);
    if after.growth_units > done.report.after.growth_units {
        done.report.rejected.push(format!(
            "corpus-decided IF flatten grew the structure ({:.1} → {:.1} growth units); \
             kept the canonical result",
            done.report.after.growth_units, after.growth_units
        ));
        return Ok(done);
    }

    let types: HashMap<&str, &str> = incumbent
        .neurons
        .iter()
        .map(|n| (n.uuid.as_str(), n.neuron_type.as_str()))
        .collect();
    let mut report = done.report;
    // Attribution of the canonical pass, taken before the flatten's neurons are
    // added: an edge canonicalisation already removed keeps its own rule.
    let canonical_removed_by: HashMap<String, String> = report
        .removed_neurons
        .iter()
        .map(|r| (r.uuid.clone(), r.rule.clone()))
        .collect();
    let mut neurons_removed = 0;
    let mut hidden_removed = 0;
    for uuid in &outcome.removed_neurons {
        let Some(&neuron_type) = types.get(uuid.as_str()) else {
            continue;
        };
        if report.removed_neurons.iter().any(|r| &r.uuid == uuid) {
            continue;
        }
        neurons_removed += 1;
        hidden_removed += usize::from(neuron_type == "hidden");
        report.removed_neurons.push(RemovedNeuron {
            uuid: uuid.clone(),
            neuron_type: neuron_type.to_string(),
            rule: CORPUS_IF_RULE.to_string(),
        });
    }
    let synapses_removed = done.creature.synapses.len() as i64 - working.synapses.len() as i64;
    report.rules.push(RuleTally {
        rule: CORPUS_IF_RULE.to_string(),
        applications: kept.len(),
        neurons_removed,
        synapses_removed,
        growth_units_saved: rule_growth_units(hidden_removed, synapses_removed),
    });
    // The edges the flatten and its cleanup removed are core's own record
    // (`CleanupOutcome::removed_synapses`); Ockham does not restate which edges
    // into a decided IF survive. An untyped edge at an IF is its positive role.
    let flattened: HashSet<(&str, &str, SynapseType)> = outcome
        .removed_synapses
        .iter()
        .map(|k| (k.from_uuid.as_str(), k.to_uuid.as_str(), if_role(k.role)))
        .collect();
    let flatten_removed_neurons: HashSet<&str> =
        outcome.removed_neurons.iter().map(String::as_str).collect();
    let in_canonical: HashSet<_> = done.creature.synapses.iter().map(synapse_key).collect();
    // In input order: what canonicalisation removed keeps its own attribution,
    // and a synapse the canonical creature still had is the flatten's when core
    // removed an endpoint (its edges go with it, whatever role core had retyped
    // them to by then, so the incumbent's role need not match core's record) or
    // lists the edge itself as removed. Anything else survived, retyped or not.
    report.removed_synapses = incumbent
        .synapses
        .iter()
        .filter_map(|s| {
            let corpus = in_canonical.contains(&synapse_key(s))
                && (flatten_removed_neurons.contains(s.from_uuid.as_str())
                    || flatten_removed_neurons.contains(s.to_uuid.as_str())
                    || flattened.contains(&(
                        s.from_uuid.as_str(),
                        s.to_uuid.as_str(),
                        if_role(neat_core::parse_synapse_type(s.synapse_type.as_deref())),
                    )));
            if in_canonical.contains(&synapse_key(s)) && !corpus {
                return None;
            }
            let rule = if corpus {
                CORPUS_IF_RULE.to_string()
            } else {
                attributed_rule(s, &canonical_removed_by)
            };
            Some(RemovedSynapse {
                from_uuid: s.from_uuid.clone(),
                to_uuid: s.to_uuid.clone(),
                weight: s.weight,
                rule,
            })
        })
        .collect();
    report.changed = true;
    report.after = after;
    report.growth_units_saved = report.before.growth_units - report.after.growth_units;
    Ok(Canonicalisation {
        creature: working,
        report,
    })
}

/// The identity of a synapse as the reports key it: `(from, to, type)`.
fn synapse_key(s: &neat_core::SynapseExport) -> (String, String, Option<String>) {
    (
        s.from_uuid.clone(),
        s.to_uuid.clone(),
        s.synapse_type.clone(),
    )
}

/// An untyped edge into an IF is its positive role, so the two spell one key.
fn if_role(role: SynapseType) -> SynapseType {
    match role {
        SynapseType::Standard => SynapseType::Positive,
        other => other,
    }
}

/// The rule of the step that removed one of `s`'s endpoints, else [`UNATTRIBUTED`].
fn attributed_rule(s: &neat_core::SynapseExport, removed_by: &HashMap<String, String>) -> String {
    removed_by
        .get(&s.from_uuid)
        .or_else(|| removed_by.get(&s.to_uuid))
        .cloned()
        .unwrap_or_else(|| UNATTRIBUTED.to_string())
}

/// Synapses of `before` absent from `after`, in input order, by `(from, to, type)`.
///
/// Attributed to the rule that removed one of the endpoints, else
/// [`UNATTRIBUTED`].
fn removed_synapses(
    before: &CreatureExport,
    after: &CreatureExport,
    removed_by: &HashMap<String, String>,
) -> Vec<RemovedSynapse> {
    let kept: HashSet<_> = after.synapses.iter().map(synapse_key).collect();
    before
        .synapses
        .iter()
        .filter(|s| !kept.contains(&synapse_key(s)))
        .map(|s| RemovedSynapse {
            from_uuid: s.from_uuid.clone(),
            to_uuid: s.to_uuid.clone(),
            weight: s.weight,
            rule: attributed_rule(s, removed_by),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{creature, neuron, synapse, typed_synapse};
    use neat_core::{
        CompactRule, StaticIfRewrite, SynapseType, check_frozen_topology, compile_creature,
    };

    /// `input-0 →(2) h1 →(3) h2 →(1) output-0`, all IDENTITY.
    fn identity_chain() -> CreatureExport {
        creature(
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
        )
    }

    #[test]
    fn an_identity_chain_folds_the_relay_core_allows() {
        let incumbent = identity_chain();
        let done = canonicalise(&incumbent).unwrap();
        let r = &done.report;
        assert!(r.changed, "{}", r.summary());
        // Core folds a relay fed straight by an observation input only when its
        // inbound weight is ±1 and its bias ±0 (NEAT-AI-core#864). `h1`'s is
        // 2.0, so `h1` stays and only `h2` folds into `h1 → output-0`.
        assert_eq!((r.before.hidden_neurons, r.after.hidden_neurons), (2, 1));
        assert_eq!(
            r.passes, 2,
            "one fold, then the no-op that proves the fixed point"
        );
        assert!(r.growth_units_saved > 0.0);
        assert!(r.rejected.is_empty(), "{:?}", r.rejected);
        assert!(r.collapse_skips.is_empty());
        let edges: Vec<(&str, &str, f64)> = done
            .creature
            .synapses
            .iter()
            .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str(), s.weight))
            .collect();
        assert_eq!(edges, vec![("input-0", "h1", 2.0), ("h1", "output-0", 3.0)]);
        assert_eq!(r.removed_neurons.len(), 1);
        assert_eq!(r.removed_neurons[0].uuid, "h2");
        assert_eq!(r.removed_neurons[0].neuron_type, "hidden");
        // Rule names are core's, not Ockham's.
        let name = CompactRule::IdentityChainFold.name();
        assert_eq!(r.removed_neurons[0].rule, name);
        assert_eq!(r.rules.len(), 1);
        assert_eq!(r.rules[0].rule, name);
        assert_eq!(r.rules[0].neurons_removed, 1);
        assert_eq!(r.rules[0].synapses_removed, 1);
        assert!((r.rules[0].growth_units_saved - r.growth_units_saved).abs() <= 1e-9);
        // `h1 → h2` and `h2 → output-0` are gone, attributed to the fold.
        let gone: Vec<(&str, &str, &str)> = r
            .removed_synapses
            .iter()
            .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str(), s.rule.as_str()))
            .collect();
        assert_eq!(gone, vec![("h1", "h2", name), ("h2", "output-0", name)]);
        assert_eq!(incumbent.neurons.len(), 3, "incumbent untouched");
    }

    #[test]
    fn a_relay_behind_a_listed_identity_source_folds_to_a_fixed_point() {
        // `h1` (input-fed with weight 2.0, kept) → `r1` → `r2` → output: both
        // relays fold in one core pass, and the adapter loops again to see the
        // no-op that proves the fixed point.
        let incumbent = creature(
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
                synapse("r1", "r2", 5.0),
                synapse("r2", "output-0", 1.0),
            ],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert_eq!(done.report.after.hidden_neurons, 1);
        assert_eq!(
            done.report.passes, 2,
            "one folding pass, then the no-op that proves the fixed point"
        );
        assert_eq!(done.report.removed_neurons.len(), 2);
        let last = done.creature.synapses.last().unwrap();
        assert_eq!(
            (last.from_uuid.as_str(), last.to_uuid.as_str()),
            ("h1", "output-0")
        );
        assert!((last.weight - 15.0).abs() <= 1e-9, "{}", last.weight);
        neat_core::validate_no_duplicate_synapses(&done.creature).unwrap();
        assert_same_outputs(&incumbent, &done.creature, &grid(1));
    }

    #[test]
    fn an_already_canonical_creature_is_unchanged() {
        let incumbent = creature(
            1,
            1,
            vec![neuron("output", "output-0", 0.0, Some("IDENTITY"))],
            vec![synapse("input-0", "output-0", 1.5)],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert!(!done.report.changed);
        assert_eq!(done.report.passes, 1);
        assert!(done.report.rules.is_empty());
        assert!(done.report.removed_neurons.is_empty());
        assert!(done.report.removed_synapses.is_empty());
        assert_eq!(done.report.growth_units_saved, 0.0);
        assert!(
            done.report.rejected.is_empty(),
            "{:?}",
            done.report.rejected
        );
        assert!(
            done.report.summary().contains("already canonical"),
            "{}",
            done.report.summary()
        );
        assert_eq!(done.creature, incumbent);
    }

    #[test]
    fn an_invalid_incumbent_is_refused() {
        let mut bad = identity_chain();
        bad.synapses.push(synapse("input-0", "nowhere", 1.0));
        let err = canonicalise(&bad).unwrap_err();
        assert!(matches!(err, CleanupError::InvalidIncumbent(_)), "{err:?}");
        assert!(err.to_string().contains("before cleanup"), "{err}");
    }

    #[test]
    fn a_hidden_neuron_retyped_to_constant_before_folding_is_reported_as_hidden() {
        // `h_const`'s only inbound synapse has weight 0.0, so core retypes it
        // to `constant` in one call and folds it away in a later one. The
        // report must still count and type it as the hidden neuron it was.
        let incumbent = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_const", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_const", 0.0),
                synapse("h_const", "output-0", 2.0),
                synapse("input-0", "output-0", 1.0),
            ],
        );
        let done = canonicalise(&incumbent).unwrap();
        let r = &done.report;
        assert!(r.changed, "{}", r.summary());
        assert_eq!((r.before.hidden_neurons, r.after.hidden_neurons), (1, 0));
        assert_eq!(r.removed_neurons.len(), 1, "{:?}", r.removed_neurons);
        assert_eq!(r.removed_neurons[0].uuid, "h_const");
        assert_eq!(r.removed_neurons[0].neuron_type, "hidden");
        let per_rule_growth: f64 = r.rules.iter().map(|t| t.growth_units_saved).sum();
        assert!(
            (per_rule_growth - r.growth_units_saved).abs() <= 1e-9,
            "per-rule {per_rule_growth} vs total {}: {:?}",
            r.growth_units_saved,
            r.rules
        );
        let per_rule_neurons: usize = r.rules.iter().map(|t| t.neurons_removed).sum();
        assert_eq!(per_rule_neurons, r.removed_neurons.len());
    }

    #[test]
    fn retain_original_resets_the_report_and_records_why() {
        let mut report = canonicalise(&identity_chain()).unwrap().report;
        assert!(report.changed);
        report.retain_original("score fell".into());
        assert!(!report.changed);
        assert_eq!(report.after, report.before);
        assert_eq!(report.growth_units_saved, 0.0);
        assert!(report.rules.is_empty());
        assert!(report.removed_neurons.is_empty());
        assert!(report.removed_synapses.is_empty());
        assert_eq!(report.rejected, vec!["score fell".to_string()]);
        assert_eq!(report.hidden_removed(), 0);
        assert_eq!(report.synapses_removed(), 0);
    }

    #[test]
    fn the_report_is_deterministic() {
        let a = canonicalise(&identity_chain()).unwrap();
        let b = canonicalise(&identity_chain()).unwrap();
        assert_eq!(a.report, b.report);
        assert_eq!(a.creature, b.creature);
    }

    #[test]
    fn the_report_round_trips_through_json_with_camel_case_fields() {
        let report = canonicalise(&identity_chain()).unwrap().report;
        let json = serde_json::to_value(&report).unwrap();
        for key in [
            "changed",
            "passes",
            "before",
            "after",
            "growthUnitsSaved",
            "rules",
            "removedNeurons",
            "removedSynapses",
            "collapseSkips",
            "rejected",
        ] {
            assert!(json.get(key).is_some(), "missing {key}");
        }
        let back: CleanupReport = serde_json::from_value(json).unwrap();
        assert_eq!(back, report);
    }

    /// Outputs of `creature` over `inputs`, one activation per record.
    fn outputs(creature: &CreatureExport, inputs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut net = compile_creature(creature).expect("compiles");
        inputs
            .iter()
            .map(|x| net.activate(x, creature.output))
            .collect()
    }

    /// Assert the canonicalised creature matches the incumbent output for output.
    fn assert_same_outputs(before: &CreatureExport, after: &CreatureExport, inputs: &[Vec<f32>]) {
        let a = outputs(before, inputs);
        let b = outputs(after, inputs);
        for (x, (u, v)) in inputs.iter().zip(a.iter().zip(&b)) {
            for (p, q) in u.iter().zip(v) {
                assert!((p - q).abs() <= 1e-5, "input {x:?}: {u:?} vs {v:?}");
            }
        }
    }

    fn grid(width: usize) -> Vec<Vec<f32>> {
        [0.0f32, 1.0, -2.5, 3.25]
            .iter()
            .map(|&x| (0..width).map(|i| x + i as f32 * 0.5).collect())
            .collect()
    }

    fn has_neuron(creature: &CreatureExport, uuid: &str) -> bool {
        creature.neurons.iter().any(|n| n.uuid == uuid)
    }

    fn fired(report: &CleanupReport, rule: CompactRule) -> bool {
        report.rules.iter().any(|t| t.rule == rule.name())
    }

    /// `h_dead`'s only outgoing synapse carries weight exactly zero, so
    /// dropping it strands the neuron; `h_live` feeds the output for real.
    ///
    /// NEAT-AI-core refuses a hidden neuron with no inward or outward
    /// connection, so a *valid* incumbent never carries dead structure
    /// outright: dead wood is what an exact rewrite exposes.
    fn creature_with_dead_branch() -> CreatureExport {
        creature(
            2,
            1,
            vec![
                neuron("hidden", "h_live", 0.1, Some("TANH")),
                neuron("hidden", "h_dead", 0.2, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_live", 0.7),
                synapse("input-1", "h_dead", 0.9),
                synapse("h_live", "output-0", 1.3),
                synapse("h_dead", "output-0", 0.0),
            ],
        )
    }

    #[test]
    fn dead_branch_is_removed_and_outputs_are_identical() {
        let incumbent = creature_with_dead_branch();
        let done = canonicalise(&incumbent).unwrap();
        assert!(done.report.changed);
        assert!(fired(&done.report, CompactRule::Cleanup));
        assert!(!has_neuron(&done.creature, "h_dead"));
        assert!(has_neuron(&done.creature, "h_live"));
        assert_eq!(done.report.hidden_removed(), 1);
        assert!(done.report.growth_units_saved > 0.0);
        assert!(
            done.report
                .removed_neurons
                .iter()
                .any(|n| n.uuid == "h_dead" && n.rule == CompactRule::Cleanup.name())
        );
        assert!(
            done.report
                .removed_synapses
                .iter()
                .any(|s| s.from_uuid == "input-1" && s.to_uuid == "h_dead")
        );
        assert_same_outputs(&incumbent, &done.creature, &grid(2));
        assert_eq!(incumbent.neurons.len(), 3, "incumbent untouched");
    }

    #[test]
    fn a_chain_with_no_path_to_an_output_is_removed_recursively() {
        // `h2 → output-0` carries weight zero, so the whole `h1 → h2` chain
        // loses its path to the output one neuron at a time.
        let incumbent = creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("TANH")),
                neuron("hidden", "h2", 0.0, Some("TANH")),
                neuron("hidden", "h3", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("input-0", "h3", 1.0),
                synapse("h1", "h2", 1.0),
                synapse("h2", "output-0", 0.0),
                synapse("h3", "output-0", 1.0),
            ],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert!(!has_neuron(&done.creature, "h1"));
        assert!(!has_neuron(&done.creature, "h2"));
        assert!(has_neuron(&done.creature, "h3"));
        assert_same_outputs(&incumbent, &done.creature, &grid(1));
    }

    #[test]
    fn a_hidden_neuron_with_no_incoming_is_constant_folded_exactly() {
        // `input-0 → h_const` carries weight zero, so `h_const` becomes the
        // constant `TANH(bias)` the moment that synapse goes.
        let incumbent = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_const", 0.5, Some("TANH")),
                neuron("output", "output-0", 0.25, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_const", 0.0),
                synapse("input-0", "output-0", 1.0),
                synapse("h_const", "output-0", 2.0),
            ],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert!(fired(&done.report, CompactRule::ConstantFold));
        assert!(!has_neuron(&done.creature, "h_const"));
        assert_same_outputs(&incumbent, &done.creature, &grid(1));
    }

    #[test]
    fn exactly_zero_weight_synapses_are_removed() {
        let incumbent = creature(
            2,
            1,
            vec![
                neuron("hidden", "h1", 0.1, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 0.8),
                synapse("input-1", "h1", 0.0),
                synapse("h1", "output-0", 1.0),
            ],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert!(fired(&done.report, CompactRule::ZeroWeightPrune));
        assert!(
            !done
                .creature
                .synapses
                .iter()
                .any(|s| s.from_uuid == "input-1")
        );
        assert!(has_neuron(&done.creature, "h1"));
        assert_same_outputs(&incumbent, &done.creature, &grid(2));
    }

    #[test]
    fn a_tiny_non_zero_weight_is_kept() {
        let incumbent = creature(
            2,
            1,
            vec![
                neuron("hidden", "h1", 0.1, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 0.8),
                synapse("input-1", "h1", 1e-18),
                synapse("h1", "output-0", 1.0),
            ],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert!(!done.report.changed, "{}", done.report.summary());
        assert!(
            done.creature
                .synapses
                .iter()
                .any(|s| s.from_uuid == "input-1" && s.weight == 1e-18),
            "a near-zero weight is not a zero weight; only the scorer may cut it"
        );
    }

    #[test]
    fn a_zero_weight_into_an_aggregate_target_is_kept() {
        let incumbent = creature(
            2,
            1,
            vec![
                neuron("hidden", "h_agg", 0.0, Some("MINIMUM")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_agg", 1.0),
                synapse("input-1", "h_agg", 0.0),
                synapse("h_agg", "output-0", 1.0),
            ],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert!(
            done.creature
                .synapses
                .iter()
                .any(|s| s.to_uuid == "h_agg" && s.weight == 0.0),
            "an aggregate reduces its whole range; a member may not be dropped"
        );
        assert_same_outputs(&incumbent, &done.creature, &grid(2));
    }

    #[test]
    fn a_zero_weight_typed_synapse_is_kept() {
        let incumbent = creature(
            2,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                typed_synapse("input-0", "h1", 1.0, "condition"),
                typed_synapse("input-1", "h1", 0.0, "positive"),
                typed_synapse("input-1", "h1", 1.0, "negative"),
                synapse("h1", "output-0", 1.0),
            ],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert_eq!(done.creature.synapses.len(), incumbent.synapses.len());
        assert_same_outputs(&incumbent, &done.creature, &grid(2));
    }

    #[test]
    fn two_zero_weight_feeds_of_one_output_never_both_go() {
        // Against the untouched incoming count neither synapse is "the last
        // one", so a batch that does not count down as it selects would strand
        // the output with no feed at all.
        let incumbent = creature(
            2,
            1,
            vec![neuron("output", "output-0", 0.4, Some("IDENTITY"))],
            vec![
                synapse("input-0", "output-0", 0.0),
                synapse("input-1", "output-0", 0.0),
            ],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert_eq!(
            done.creature.synapses.len(),
            1,
            "one feed must survive: {:?}",
            done.creature.synapses
        );
        assert_same_outputs(&incumbent, &done.creature, &grid(2));
    }

    #[test]
    fn the_last_incoming_synapse_of_an_output_is_kept() {
        let incumbent = creature(
            1,
            1,
            vec![neuron("output", "output-0", 0.4, Some("IDENTITY"))],
            vec![synapse("input-0", "output-0", 0.0)],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert!(!done.report.changed);
        assert_eq!(done.creature.synapses.len(), 1);
    }

    #[test]
    fn the_report_totals_agree_with_the_snapshots() {
        let incumbent = creature_with_dead_branch();
        let done = canonicalise(&incumbent).unwrap();
        let report = &done.report;
        assert_eq!(report.after, StructureSnapshot::of(&done.creature));
        assert!(
            (report.growth_units_saved - (report.before.growth_units - report.after.growth_units))
                .abs()
                <= 1e-12
        );
        let by_rule: f64 = report.rules.iter().map(|t| t.growth_units_saved).sum();
        assert!(
            (by_rule - report.growth_units_saved).abs() <= 1e-9,
            "per-rule {by_rule} vs total {}",
            report.growth_units_saved
        );
        assert_eq!(
            report
                .rules
                .iter()
                .map(|t| t.neurons_removed)
                .sum::<usize>(),
            report.removed_neurons.len()
        );
    }

    /// Verify the report describes incumbent removals, not core's temporary
    /// canonical constants, and still accounts for the complete net savings.
    fn assert_incumbent_removal_totals(incumbent: &CreatureExport, done: &Canonicalisation) {
        let r = &done.report;
        assert!(r.changed, "{}", r.summary());
        assert_eq!(r.after, StructureSnapshot::of(&done.creature));
        assert!(r.rejected.is_empty(), "{:?}", r.rejected);
        assert!(!has_neuron(&done.creature, "c1"));
        assert!(!has_neuron(&done.creature, "m"));
        assert_eq!(r.removed_neurons.len(), 2);
        assert!(
            r.removed_neurons
                .iter()
                .all(|n| has_neuron(incumbent, &n.uuid))
        );
        assert_eq!(
            r.rules.iter().map(|t| t.neurons_removed).sum::<usize>(),
            r.removed_neurons.len()
        );
        assert_eq!(
            r.rules.iter().map(|t| t.synapses_removed).sum::<i64>(),
            r.synapses_removed()
        );
        let saved: f64 = r.rules.iter().map(|t| t.growth_units_saved).sum();
        assert!((saved - r.growth_units_saved).abs() <= 1e-9);
        assert_same_outputs(incumbent, &done.creature, &grid(2));
    }

    #[test]
    fn core_created_constant_removed_in_same_pass_is_not_an_incumbent_removal() {
        let incumbent = creature(
            2,
            1,
            vec![
                neuron("constant", "c1", 0.5, None),
                neuron("hidden", "m", 0.0, Some("MAXIMUM")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("c1", "m", 2.0),
                synapse("input-0", "m", 1.0),
                synapse("m", "output-0", 0.0),
                synapse("input-1", "output-0", 1.0),
            ],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert_incumbent_removal_totals(&incumbent, &done);
    }

    #[test]
    fn core_created_if_role_constant_removed_in_same_pass_is_not_an_incumbent_removal() {
        let incumbent = creature(
            2,
            1,
            vec![
                neuron("constant", "c1", 0.5, None),
                neuron("hidden", "m", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                typed_synapse("input-0", "m", 1.0, "condition"),
                typed_synapse("c1", "m", 2.0, "positive"),
                typed_synapse("input-1", "m", 1.0, "negative"),
                synapse("m", "output-0", 0.0),
                synapse("input-1", "output-0", 1.0),
            ],
        );
        let done = canonicalise(&incumbent).unwrap();
        assert_incumbent_removal_totals(&incumbent, &done);
    }

    /// IF `m` reads `input-0` as its condition; `h_pos` / `h_neg` are its arms.
    fn corpus_if_creature() -> CreatureExport {
        creature(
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
        )
    }

    fn positive_m() -> Vec<StaticIfRewrite> {
        vec![StaticIfRewrite {
            uuid: "m".into(),
            branch: SynapseType::Positive,
        }]
    }

    #[test]
    fn flattening_a_corpus_decided_if_drops_the_untaken_branch_and_reports_it() {
        let incumbent = corpus_if_creature();
        let done =
            flatten_corpus_decided(canonicalise(&incumbent).unwrap(), &incumbent, &positive_m())
                .unwrap();
        assert!(done.creature.neurons.iter().all(|n| n.uuid != "h_neg"));
        validate_creature(&done.creature).expect("valid");
        let tally = done
            .report
            .rules
            .iter()
            .find(|t| t.rule == CORPUS_IF_RULE)
            .expect("corpusDecidedIf tally");
        assert_eq!(tally.applications, 1);
        assert!(
            done.report
                .removed_neurons
                .iter()
                .any(|r| r.uuid == "h_neg" && r.rule == CORPUS_IF_RULE)
        );
        for (from, to) in [("input-0", "m"), ("h_neg", "m")] {
            assert!(
                done.report
                    .removed_synapses
                    .iter()
                    .any(|r| r.from_uuid == from && r.to_uuid == to && r.rule == CORPUS_IF_RULE),
                "{from} -> {to} missing from {:?}",
                done.report.removed_synapses
            );
        }
        // The positive arm's edge survives (core clears its role), so it is not
        // reported as removed, and the list agrees with the tally.
        assert!(
            done.report
                .removed_synapses
                .iter()
                .all(|r| !(r.from_uuid == "h_pos" && r.to_uuid == "m")),
            "surviving h_pos -> m listed as removed: {:?}",
            done.report.removed_synapses
        );
        assert!(
            done.creature
                .synapses
                .iter()
                .any(|s| s.from_uuid == "h_pos" && s.to_uuid == "m")
        );
        let listed = done
            .report
            .removed_synapses
            .iter()
            .filter(|r| r.rule == CORPUS_IF_RULE)
            .count() as i64;
        assert_eq!(listed, tally.synapses_removed);
        assert!(done.report.changed);
        let rows: Vec<Vec<f32>> = [-3.0f32, 0.0, 0.25, 4.0]
            .iter()
            .map(|&b| vec![2.0, b])
            .collect();
        assert_same_outputs(&incumbent, &done.creature, &rows);
    }

    #[test]
    fn one_source_feeding_both_arms_reports_the_dropped_edge_not_the_surviving_one() {
        // `h` feeds the positive role (untyped) and the negative role of `m`.
        let mut incumbent = creature(
            2,
            1,
            vec![
                neuron("hidden", "h", 0.0, Some("TANH")),
                neuron("hidden", "m", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-1", "h", 1.0),
                typed_synapse("input-0", "m", 1.0, "condition"),
                synapse("h", "m", 2.0),
                typed_synapse("h", "m", 3.0, "negative"),
                synapse("m", "output-0", 1.0),
            ],
        );
        sort_synapses_canonically(&mut incumbent);
        let decided = vec![StaticIfRewrite {
            uuid: "m".into(),
            branch: SynapseType::Negative,
        }];
        let done = flatten_corpus_decided(canonicalise(&incumbent).unwrap(), &incumbent, &decided)
            .unwrap();
        validate_creature(&done.creature).expect("valid");
        let listed: Vec<_> = done
            .report
            .removed_synapses
            .iter()
            .filter(|r| r.rule == CORPUS_IF_RULE)
            .map(|r| (r.from_uuid.as_str(), r.to_uuid.as_str(), r.weight))
            .collect();
        assert!(listed.contains(&("input-0", "m", 1.0)), "{listed:?}");
        assert!(
            listed.contains(&("h", "m", 2.0)),
            "dropped untyped edge missing: {listed:?}"
        );
        assert!(
            !listed.contains(&("h", "m", 3.0)),
            "surviving negative edge listed as removed: {listed:?}"
        );
        let tally = done
            .report
            .rules
            .iter()
            .find(|t| t.rule == CORPUS_IF_RULE)
            .expect("corpusDecidedIf tally");
        assert_eq!(listed.len() as i64, tally.synapses_removed);
        assert_eq!(tally.synapses_removed, 2);
    }

    #[test]
    fn an_edge_canonicalisation_removed_keeps_its_rule_when_the_flatten_removes_its_neuron() {
        let mut incumbent = corpus_if_creature();
        incumbent.synapses.push(synapse("input-0", "h_neg", 0.0));
        sort_synapses_canonically(&mut incumbent);
        let canonical = canonicalise(&incumbent).unwrap();
        let canonical_entry = canonical
            .report
            .removed_synapses
            .iter()
            .find(|r| r.from_uuid == "input-0" && r.to_uuid == "h_neg")
            .expect("canonicalisation removes the zero-weight edge")
            .clone();
        assert_ne!(canonical_entry.rule, CORPUS_IF_RULE);
        assert!(has_neuron(&canonical.creature, "h_neg"));
        let done = flatten_corpus_decided(canonical, &incumbent, &positive_m()).unwrap();
        assert!(!has_neuron(&done.creature, "h_neg"));
        let entry = done
            .report
            .removed_synapses
            .iter()
            .find(|r| r.from_uuid == "input-0" && r.to_uuid == "h_neg")
            .expect("edge still listed");
        assert_eq!(entry.rule, canonical_entry.rule);
        let tally = done
            .report
            .rules
            .iter()
            .find(|t| t.rule == CORPUS_IF_RULE)
            .expect("corpusDecidedIf tally");
        let listed = done
            .report
            .removed_synapses
            .iter()
            .filter(|r| r.rule == CORPUS_IF_RULE)
            .count() as i64;
        assert_eq!(listed, tally.synapses_removed);
    }

    #[test]
    fn an_edge_retyped_by_one_flatten_then_removed_with_its_neuron_is_still_reported() {
        // `m` and `output-0` are both decided: `m` Negative, `output-0` Positive.
        // Core clears the surviving `input-1 -> m` negative edge to the standard
        // role, then removes `m` as dead once `output-0` no longer reads it, so
        // the removal is recorded under a role the incumbent's edge never had.
        let mut incumbent = creature(
            2,
            1,
            vec![
                neuron("hidden", "m", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IF")),
            ],
            vec![
                typed_synapse("input-0", "m", 1.0, "condition"),
                typed_synapse("input-1", "m", 2.0, "positive"),
                typed_synapse("input-1", "m", 3.0, "negative"),
                typed_synapse("input-0", "output-0", -1.0, "condition"),
                typed_synapse("input-1", "output-0", 1.0, "positive"),
                typed_synapse("m", "output-0", 1.0, "negative"),
            ],
        );
        sort_synapses_canonically(&mut incumbent);
        let decided = vec![
            StaticIfRewrite {
                uuid: "m".into(),
                branch: SynapseType::Negative,
            },
            StaticIfRewrite {
                uuid: "output-0".into(),
                branch: SynapseType::Positive,
            },
        ];
        let canonical = canonicalise(&incumbent).unwrap();
        assert!(has_neuron(&canonical.creature, "m"));
        let done = flatten_corpus_decided(canonical, &incumbent, &decided).unwrap();
        validate_creature(&done.creature).expect("valid");
        assert!(!has_neuron(&done.creature, "m"));
        let listed: Vec<_> = done
            .report
            .removed_synapses
            .iter()
            .filter(|r| r.rule == CORPUS_IF_RULE)
            .map(|r| (r.from_uuid.as_str(), r.to_uuid.as_str(), r.weight))
            .collect();
        for edge in [
            ("input-0", "m", 1.0),
            ("input-1", "m", 2.0),
            ("input-1", "m", 3.0),
            ("m", "output-0", 1.0),
            ("input-0", "output-0", -1.0),
        ] {
            assert!(listed.contains(&edge), "{edge:?} missing from {listed:?}");
        }
        assert!(
            !listed.contains(&("input-1", "output-0", 1.0)),
            "surviving edge listed as removed: {listed:?}"
        );
        let tally = done
            .report
            .rules
            .iter()
            .find(|t| t.rule == CORPUS_IF_RULE)
            .expect("corpusDecidedIf tally");
        assert_eq!(tally.synapses_removed, 5);
        assert_eq!(listed.len() as i64, tally.synapses_removed);
    }

    #[test]
    fn flattening_with_no_decided_if_returns_the_canonical_result_unchanged() {
        let incumbent = corpus_if_creature();
        let canonical = canonicalise(&incumbent).unwrap();
        let done = flatten_corpus_decided(canonical.clone(), &incumbent, &[]).unwrap();
        assert_eq!(done.creature, canonical.creature);
        assert_eq!(done.report, canonical.report);
    }

    #[test]
    fn a_claim_core_refuses_is_an_error_naming_the_neuron() {
        let incumbent = corpus_if_creature();
        let bogus = vec![StaticIfRewrite {
            uuid: "h_pos".into(),
            branch: SynapseType::Positive,
        }];
        let err = flatten_corpus_decided(canonicalise(&incumbent).unwrap(), &incumbent, &bogus)
            .unwrap_err();
        match err {
            CleanupError::CorpusIf(m) => assert!(m.contains("h_pos"), "{m}"),
            other => panic!("expected CorpusIf, got {other:?}"),
        }
    }

    /// Two decided IFs: `m` (arms `h_pos` / `h_neg`) and `n` (arms `g_pos` / `g_neg`).
    fn two_if_creature() -> CreatureExport {
        creature(
            2,
            1,
            vec![
                neuron("hidden", "h_pos", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_neg", 0.0, Some("TANH")),
                neuron("hidden", "m", 0.0, Some("IF")),
                neuron("hidden", "g_pos", 0.0, Some("IDENTITY")),
                neuron("hidden", "g_neg", 0.0, Some("TANH")),
                neuron("hidden", "n", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-1", "h_pos", 1.0),
                synapse("input-1", "h_neg", 1.0),
                typed_synapse("input-0", "m", 1.0, "condition"),
                typed_synapse("h_pos", "m", 1.0, "positive"),
                typed_synapse("h_neg", "m", 1.0, "negative"),
                synapse("m", "output-0", 1.0),
                synapse("input-1", "g_pos", 1.0),
                synapse("input-1", "g_neg", 1.0),
                typed_synapse("input-0", "n", 1.0, "condition"),
                typed_synapse("g_pos", "n", 1.0, "positive"),
                typed_synapse("g_neg", "n", 1.0, "negative"),
                synapse("n", "output-0", 1.0),
            ],
        )
    }

    fn freeze_neuron(creature: &mut CreatureExport, uuid: &str) {
        let n = creature
            .neurons
            .iter_mut()
            .find(|n| n.uuid == uuid)
            .expect("neuron to freeze");
        n.frozen = Some(true);
    }

    #[test]
    fn a_frozen_decided_if_is_left_in_place_and_the_other_is_still_flattened() {
        let mut incumbent = two_if_creature();
        freeze_neuron(&mut incumbent, "m");
        sort_synapses_canonically(&mut incumbent);
        let decided = vec![
            StaticIfRewrite {
                uuid: "m".into(),
                branch: SynapseType::Positive,
            },
            StaticIfRewrite {
                uuid: "n".into(),
                branch: SynapseType::Positive,
            },
        ];
        let done = flatten_corpus_decided(canonicalise(&incumbent).unwrap(), &incumbent, &decided)
            .expect("a frozen refusal is not an error");
        validate_creature(&done.creature).expect("valid");
        // The frozen IF keeps its squash, its synapses and its frozen mark.
        let m = done
            .creature
            .neurons
            .iter()
            .find(|n| n.uuid == "m")
            .expect("frozen IF left in place");
        assert_eq!(m.squash.as_deref(), Some("IF"));
        assert_eq!(m.frozen, Some(true));
        for (from, to) in [
            ("input-0", "m"),
            ("h_pos", "m"),
            ("h_neg", "m"),
            ("m", "output-0"),
        ] {
            assert!(
                done.creature
                    .synapses
                    .iter()
                    .any(|s| s.from_uuid == from && s.to_uuid == to),
                "{from} -> {to} missing"
            );
        }
        // The other decided IF is flattened: gone, or no longer an IF.
        assert!(
            done.creature
                .neurons
                .iter()
                .all(|x| x.uuid != "n" || x.squash.as_deref() != Some("IF")),
            "n still an IF"
        );
        assert!(!has_neuron(&done.creature, "g_neg"));
        let tally = done
            .report
            .rules
            .iter()
            .find(|t| t.rule == CORPUS_IF_RULE)
            .expect("corpusDecidedIf tally");
        assert_eq!(tally.applications, 1, "only the flattened IF is counted");
        assert!(
            done.report
                .rejected
                .iter()
                .any(|r| r.contains("corpus-decided IF m ")),
            "frozen IF not named in rejected: {:?}",
            done.report.rejected
        );
        check_frozen_topology(&incumbent, &done.creature).expect("frozen topology kept");
    }

    #[test]
    fn a_lone_frozen_decided_if_keeps_the_canonical_result_and_records_it() {
        let mut incumbent = corpus_if_creature();
        freeze_neuron(&mut incumbent, "m");
        let canonical = canonicalise(&incumbent).unwrap();
        let done = flatten_corpus_decided(canonical.clone(), &incumbent, &positive_m())
            .expect("a frozen refusal is not an error");
        assert_eq!(done.creature, canonical.creature);
        assert!(done.report.rules.iter().all(|t| t.rule != CORPUS_IF_RULE));
        assert!(
            done.report
                .rejected
                .iter()
                .any(|r| r.contains("corpus-decided IF m ")),
            "frozen IF not named in rejected: {:?}",
            done.report.rejected
        );
    }
}
