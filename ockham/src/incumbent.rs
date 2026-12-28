//! Immutable incumbent creature (Issue #2).
//!
//! The supplied creature is read once, required to be forward-only, validated
//! through NEAT-AI-core `creature_validate`, checksummed, and copied
//! byte-for-byte into the run workspace. Nothing in Ockham ever writes to the
//! source path.
//!
//! Loading, checksums, the round-trip check and the verified copy belong to
//! [`neat_core::incumbent`] (NEAT-AI-core#1104). This module adds what is
//! Ockham's own: the forward-only and `creature_validate` rules, the frozen
//! guards and the metadata file.

use std::fmt;
use std::ops::Deref;
use std::path::Path;

use neat_core::incumbent as core_incumbent;
use neat_core::{CreatureExport, ValidateOptions, creature_validate};
use serde::{Deserialize, Serialize};

pub use neat_core::incumbent::{now_unix, sha256_hex};

/// Options every Ockham incumbent and candidate is validated with.
///
/// `forward_only: true` is the v1 contract: recurrent / self-connected
/// creatures are out of scope.
pub const OCKHAM_VALIDATE_OPTIONS: ValidateOptions = ValidateOptions {
    neurons: None,
    connections: None,
    feedback_loop: None,
    forward_only: true,
};

/// Refuse unless `expected` is 64 hex digits (any ASCII case) equal to the
/// manifest's `actual` SHA-256.
///
/// Used by `audit-preservation`. Callers run it before parsing or acting on the
/// manifest, so a mismatch reads no creature or corpus and writes nothing.
///
/// # Errors
///
/// A message naming `--manifest-sha256` when `expected` is malformed, or naming
/// both digests when they differ.
pub fn refuse_unless_frozen(
    manifest_path: &Path,
    actual: &str,
    expected: &str,
) -> Result<(), String> {
    let expected_lower = expected.to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        let shown: String = expected.chars().take(80).collect();
        return Err(format!(
            "--manifest-sha256 must be 64 hex digits, got '{shown}'"
        ));
    }
    if expected_lower != actual {
        return Err(format!(
            "manifest '{}' has sha256 {actual}, not the predeclared --manifest-sha256 \
             {expected_lower}; the manifest changed after it was frozen",
            manifest_path.display()
        ));
    }
    Ok(())
}

/// Errors establishing the incumbent.
#[derive(Debug)]
pub enum IncumbentError {
    /// Version 1 rejects creatures that are not `forwardOnly: true`.
    NotForwardOnly,
    /// Canonical `creature_validate` failed.
    Invalid(String),
    /// Core could not read, accept or copy the creature.
    Core(core_incumbent::IncumbentError),
}

impl fmt::Display for IncumbentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotForwardOnly => write!(
                f,
                "v1 accepts forward-only creatures only; this creature has forwardOnly=false (recurrent/self-connected networks are out of scope)"
            ),
            Self::Invalid(m) => write!(f, "creature.validate() failed: {m}"),
            Self::Core(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for IncumbentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            // `Display` already prints the core error, so skip to its cause.
            Self::Core(e) => e.source(),
            Self::NotForwardOnly | Self::Invalid(_) => None,
        }
    }
}

impl From<core_incumbent::IncumbentError> for IncumbentError {
    fn from(e: core_incumbent::IncumbentError) -> Self {
        Self::Core(e)
    }
}

/// The immutable starting creature: core's incumbent, held to Ockham's rules.
///
/// It can only be built through [`Incumbent::load`] or
/// [`Incumbent::from_creature`], so holding one means those rules passed.
#[derive(Debug, Clone)]
pub struct Incumbent(core_incumbent::Incumbent);

impl Deref for Incumbent {
    type Target = core_incumbent::Incumbent;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Metadata written beside the workspace copy.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct IncumbentMeta {
    /// SHA-256 of the source bytes.
    pub checksum: String,
    /// Source path as supplied.
    pub source_path: String,
    /// Input width.
    pub input: usize,
    /// Output width.
    pub output: usize,
    /// Listed (non-input) neuron count.
    pub neurons: usize,
    /// Hidden neuron count.
    pub hidden_neurons: usize,
    /// Synapse count.
    pub synapses: usize,
    /// `forwardOnly` flag.
    pub forward_only: bool,
    /// Unix seconds when the workspace copy was made.
    pub created_at_unix: u64,
    /// Version of Ockham that made the copy.
    pub ockham_version: String,
}

/// Ockham's own rules, on top of what core checks for every incumbent.
fn check_ockham_rules(creature: &CreatureExport) -> Result<(), IncumbentError> {
    if !creature.forward_only {
        return Err(IncumbentError::NotForwardOnly);
    }
    creature_validate(creature, &OCKHAM_VALIDATE_OPTIONS)
        .map_err(|e| IncumbentError::Invalid(e.to_string()))?;
    Ok(())
}

/// Validate a parsed creature: compiles, no repeated synapse, round-trips,
/// forward-only, `creature_validate`.
pub fn validate_creature(creature: &CreatureExport) -> Result<(), IncumbentError> {
    core_incumbent::validate_creature(creature)?;
    check_ockham_rules(creature)
}

/// Refuse a candidate that moves a frozen part of `before` (Issue #328).
///
/// Core owns the topology rule. Ockham has no refit, so a frozen bias must not
/// move either, and core does not check biases.
pub fn guard_frozen(before: &CreatureExport, after: &CreatureExport) -> Result<(), String> {
    neat_core::check_frozen_topology(before, after).map_err(|e| format!("frozen topology: {e}"))?;
    for n in before.neurons.iter().filter(|n| n.is_frozen()) {
        let Some(m) = after.neurons.iter().find(|m| m.uuid == n.uuid) else {
            return Err(format!("frozen neuron `{}` is missing", n.uuid));
        };
        if m.bias.to_bits() != n.bias.to_bits() {
            return Err(format!(
                "frozen neuron `{}` bias moved from {} to {}",
                n.uuid, n.bias, m.bias
            ));
        }
    }
    Ok(())
}

impl Incumbent {
    /// Load and validate the incumbent from `path` without modifying it.
    pub fn load(path: &Path) -> Result<Self, IncumbentError> {
        Self::checked(core_incumbent::load_incumbent(path)?)
    }

    /// Build an incumbent from an in-memory creature (used after acceptance).
    pub fn from_creature(creature: CreatureExport, label: &str) -> Result<Self, IncumbentError> {
        Self::checked(core_incumbent::Incumbent::from_creature(creature, label)?)
    }

    fn checked(inner: core_incumbent::Incumbent) -> Result<Self, IncumbentError> {
        check_ockham_rules(&inner.creature)?;
        Ok(Self(inner))
    }

    /// Core's incumbent, for a caller that needs to own its parts.
    pub fn into_core(self) -> core_incumbent::Incumbent {
        self.0
    }

    /// Hidden (non-input, non-output, non-constant) neuron count.
    pub fn hidden_neurons(&self) -> usize {
        self.creature
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "hidden")
            .count()
    }

    /// Whether the creature still carries a visit the razor could try (#138).
    ///
    /// A hidden neuron **or** a synapse: since Issue #138 an edge cut is a
    /// candidate in its own right, so a creature whose last hidden neuron has
    /// gone may still have redundant edges worth testing. Gating the loop on
    /// hidden neurons alone would stop the razor at exactly the point the
    /// finest cut it makes becomes the only one left.
    pub fn has_visits(&self) -> bool {
        self.hidden_neurons() > 0 || !self.creature.synapses.is_empty()
    }

    /// Copy the incumbent byte-for-byte into `workspace/incumbent.json` and
    /// write `incumbent.meta.json`. Verifies the copy's checksum.
    pub fn write_workspace(&self, workspace: &Path) -> Result<IncumbentMeta, IncumbentError> {
        self.write_copy(workspace)?;
        let meta = IncumbentMeta {
            checksum: self.checksum.clone(),
            source_path: self.source_path.display().to_string(),
            input: self.creature.input,
            output: self.creature.output,
            neurons: self.creature.neurons.len(),
            hidden_neurons: self.hidden_neurons(),
            synapses: self.creature.synapses.len(),
            forward_only: self.creature.forward_only,
            created_at_unix: now_unix(),
            ockham_version: env!("CARGO_PKG_VERSION").to_string(),
        };
        let meta_path = workspace.join("incumbent.meta.json");
        let json = serde_json::to_string_pretty(&meta)
            .map_err(|e| core_incumbent::IncumbentError::Creature(e.to_string()))?;
        std::fs::write(&meta_path, json)
            .map_err(|e| core_incumbent::IncumbentError::Io(meta_path, e))?;
        Ok(meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{
        creature, hidden_identity_creature, identity_creature_json, neuron,
        recurrent_flagged_creature_json,
    };

    /// Set the frozen mark on the neuron named `uuid`.
    fn freeze_neuron(c: &mut CreatureExport, uuid: &str) {
        c.neurons
            .iter_mut()
            .find(|n| n.uuid == uuid)
            .unwrap()
            .frozen = Some(true);
    }

    /// Set the frozen mark on the synapse `from → to`.
    fn freeze_synapse(c: &mut CreatureExport, from: &str, to: &str) {
        c.synapses
            .iter_mut()
            .find(|s| s.from_uuid == from && s.to_uuid == to)
            .unwrap()
            .frozen = Some(true);
    }

    #[test]
    fn frozen_marks_survive_load_and_write() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("creature.json");
        let text = r#"{"input":1,"output":1,"neurons":[{"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY","frozen":true},{"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],"synapses":[{"fromUUID":"input-0","toUUID":"h1","weight":1.0,"frozen":true},{"fromUUID":"h1","toUUID":"output-0","weight":1.0}],"semanticVersion":"4.0.0","forwardOnly":true}"#;
        std::fs::write(&src, text).unwrap();
        let inc = Incumbent::load(&src).unwrap();
        let h1 = inc
            .creature
            .neurons
            .iter()
            .find(|n| n.uuid == "h1")
            .unwrap();
        assert_eq!(h1.frozen, Some(true));
        let syn = inc
            .creature
            .synapses
            .iter()
            .find(|s| s.from_uuid == "input-0")
            .unwrap();
        assert_eq!(syn.frozen, Some(true));
        let json = neat_core::creature_to_json(&inc.creature).unwrap();
        assert_eq!(json.matches(r#""frozen":true"#).count(), 2, "{json}");
    }

    #[test]
    fn source_is_untouched_and_copy_matches() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("creature.json");
        let text = identity_creature_json(2, 1);
        std::fs::write(&src, &text).unwrap();
        let before = std::fs::metadata(&src).unwrap().modified().unwrap();
        let inc = Incumbent::load(&src).unwrap();
        let ws = tmp.path().join("ws");
        let meta = inc.write_workspace(&ws).unwrap();
        assert_eq!(std::fs::read_to_string(&src).unwrap(), text);
        assert_eq!(std::fs::metadata(&src).unwrap().modified().unwrap(), before);
        assert_eq!(
            std::fs::read_to_string(ws.join("incumbent.json")).unwrap(),
            text
        );
        assert_eq!(meta.checksum, sha256_hex(text.as_bytes()));
        assert_eq!(meta.input, 2);
        assert!(meta.forward_only);
        assert!(ws.join("incumbent.meta.json").exists());
    }

    #[test]
    fn non_forward_only_is_rejected_before_optimisation() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("creature.json");
        let text = recurrent_flagged_creature_json(1, 1);
        std::fs::write(&src, &text).unwrap();
        let err = Incumbent::load(&src).unwrap_err();
        assert!(matches!(err, IncumbentError::NotForwardOnly), "{err}");
        assert_eq!(std::fs::read_to_string(&src).unwrap(), text);
    }

    #[test]
    fn guard_frozen_accepts_an_unchanged_creature() {
        let mut a = hidden_identity_creature(0.5, 1.0);
        freeze_neuron(&mut a, "h1");
        freeze_synapse(&mut a, "input-0", "h1");
        assert_eq!(guard_frozen(&a, &a.clone()), Ok(()));
    }

    #[test]
    fn guard_frozen_accepts_removing_a_plain_neuron() {
        let a = hidden_identity_creature(0.5, 1.0);
        let b = creature(
            1,
            1,
            vec![neuron("output", "output-0", 0.0, Some("IDENTITY"))],
            vec![],
        );
        assert_eq!(guard_frozen(&a, &b), Ok(()));
    }

    #[test]
    fn guard_frozen_refuses_removing_a_frozen_neuron() {
        let mut a = hidden_identity_creature(0.5, 1.0);
        freeze_neuron(&mut a, "h1");
        let b = creature(
            1,
            1,
            vec![neuron("output", "output-0", 0.0, Some("IDENTITY"))],
            vec![],
        );
        let err = guard_frozen(&a, &b).unwrap_err();
        assert!(err.starts_with("frozen topology:"), "{err}");
        assert!(err.contains("h1"), "{err}");
    }

    #[test]
    fn guard_frozen_refuses_a_moved_frozen_bias() {
        let mut a = hidden_identity_creature(0.5, 1.0);
        freeze_neuron(&mut a, "h1");
        let mut b = a.clone();
        b.neurons.iter_mut().find(|n| n.uuid == "h1").unwrap().bias = 0.75;
        let err = guard_frozen(&a, &b).unwrap_err();
        assert!(err.contains("h1"), "{err}");
        assert!(err.contains("0.5") && err.contains("0.75"), "{err}");
    }

    #[test]
    fn guard_frozen_allows_a_moved_plain_bias() {
        let a = hidden_identity_creature(0.5, 1.0);
        let mut b = a.clone();
        b.neurons.iter_mut().find(|n| n.uuid == "h1").unwrap().bias = 0.75;
        assert_eq!(guard_frozen(&a, &b), Ok(()));
    }

    #[test]
    fn guard_frozen_refuses_a_moved_frozen_weight() {
        let mut a = hidden_identity_creature(0.5, 1.0);
        freeze_synapse(&mut a, "input-0", "h1");
        let mut b = a.clone();
        b.synapses
            .iter_mut()
            .find(|s| s.from_uuid == "input-0")
            .unwrap()
            .weight = 0.75;
        let err = guard_frozen(&a, &b).unwrap_err();
        assert!(err.starts_with("frozen topology:"), "{err}");
    }

    #[test]
    fn malformed_creature_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("bad.json");
        std::fs::write(&src, "{\"input\": 1}").unwrap();
        assert!(matches!(
            Incumbent::load(&src),
            Err(IncumbentError::Core(
                core_incumbent::IncumbentError::Creature(_)
            ))
        ));
    }
}
