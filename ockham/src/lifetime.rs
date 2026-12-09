//! Cross-epoch lifetime coverage of the creature in hand (Issue #317).
//!
//! The current-epoch figures answer "how far has this corpus got?". These
//! answer what the fleet store can answer across every corpus it has seen:
//! how much of the creature has been checked in **any** epoch, and how many
//! corpus epochs ago each visit was last checked. Ages are counted in epochs,
//! never in wall-clock time, and a visit whose age cannot be placed in the
//! chronology is reported as `unknown` rather than guessed at.
//!
//! Every figure comes from the same screen store as the `history:` line, and
//! nothing here changes the sweep order. The computation lives on
//! [`crate::coverage::ScreenHistory::lifetime`], which owns the store; this
//! module holds the shapes it reports, as they appear in `coverage.json`.

use serde::{Deserialize, Serialize};

use crate::coverage::VisitCounts;

/// Lifetime coverage of the creature, or the reason it could not be measured.
///
/// Internally tagged on `status`: `{"status":"available", ...}` or
/// `{"status":"unavailable","reason":"..."}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "camelCase")]
pub enum Lifetime {
    /// The screen store was read and the figures were measured from it.
    Available(LifetimeCoverage),
    /// No figures: the store could not be read, was never loaded, or was read
    /// with part of it skipped, so a key without a record might have one there.
    Unavailable {
        /// Why the figures are missing; rendered beside the line.
        reason: String,
    },
}

/// Coverage of every visit on the creature across all epochs.
///
/// The population is the same one current coverage counts (#137): every
/// hidden neuron and every synapse visit key the incumbent carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LifetimeCoverage {
    /// Visits on the creature: hidden neurons plus synapse visit keys.
    pub population: usize,
    /// Visits with a record in **any** epoch.
    pub checked_ever: usize,
    /// Hidden neurons on the creature.
    pub neurons: usize,
    /// Hidden neurons with a record in any epoch.
    pub neurons_checked_ever: usize,
    /// Synapse visit keys on the creature.
    pub synapses: usize,
    /// Synapse visit keys with a record in any epoch.
    pub synapses_checked_ever: usize,
    /// Visits with no record in any epoch: new topology lands here, never in
    /// the staleness buckets.
    pub never_checked: usize,
    /// Hidden neurons with no record in any epoch.
    pub neurons_never_checked: usize,
    /// Synapse visit keys with no record in any epoch.
    pub synapses_never_checked: usize,
    /// How long ago the checked visits were last checked, in corpus epochs.
    pub staleness: Staleness,
}

impl LifetimeCoverage {
    /// `checked_ever / population * 100`, capped at `100`; `0.0` when there is
    /// no population.
    pub fn percent(&self) -> f64 {
        if self.population == 0 {
            return 0.0;
        }
        (self.checked_ever as f64 / self.population as f64 * 100.0).min(100.0)
    }
}

/// The age of each checked visit, counted in corpus epochs.
///
/// Every checked visit lands in exactly one bucket, so `current_epoch`,
/// `one_epoch`, `two_to_four_epochs`, `five_plus_epochs` and `unknown` sum to
/// the `checked_ever` they belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Staleness {
    /// Named epochs in the store, the current one included even when it has no
    /// records yet.
    pub epochs_known: usize,
    /// Visits last checked in the current epoch (0 epochs since).
    pub current_epoch: usize,
    /// Visits last checked one epoch ago.
    pub one_epoch: usize,
    /// Visits last checked two, three or four epochs ago.
    pub two_to_four_epochs: usize,
    /// Visits last checked five or more epochs ago.
    pub five_plus_epochs: usize,
    /// Checked visits whose age the chronology does not establish: a record
    /// under an unnamed epoch, a last check after the current epoch, a current
    /// epoch with no records of its own, or epochs first seen in the same
    /// second that leave the count of epochs between unsettled.
    pub unknown: usize,
    /// The greatest epochs-since among dated visits; `None` when there is none.
    pub oldest_epochs: Option<usize>,
}

/// How the visits a run attempted were first reached (Issue #317).
///
/// The first attempt on a key **not** checked in the current epoch when the run
/// opened is counted as first-ever or prior-epoch. Every other attempt is a
/// current-epoch revisit: a key checked in the current epoch when the run
/// opened, or a repeat of a key this run had already reached. The three
/// figures sum to the run's total visit attempts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VisitOrigins {
    /// Attempts on keys with no record in any epoch when the run opened.
    pub first_ever: VisitCounts,
    /// Attempts on keys with a record in some epoch, but none in the current
    /// epoch when the run opened.
    pub prior_epoch_revisits: VisitCounts,
    /// Attempts on keys already checked in the current epoch when the run
    /// opened ([`crate::coverage::Passes::revisit_attempts_run`]), plus repeat
    /// attempts within this run on a key first reached as first-ever or
    /// prior-epoch.
    pub current_epoch_revisits: VisitCounts,
}
