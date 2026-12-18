//! Seeded random sweep and sampled scorer screening (Issue #6).
//!
//! **Visits** are ordered once from a recorded seed and named
//! [`crate::ordering::Ordering`] and made **without replacement**. A visit is a
//! hidden-neuron UUID, or a synapse visit key naming one edge (Issue #135).
//!
//! A neuron visit tries an exact IDENTITY collapse, then a correlated-neuron
//! merge ([`crate::merge`], Issue #109) when discovery proposed a partner, then
//! the shared NEAT-AI-core prune ([`crate::prune`], Issue #182), then a constant
//! substitution ([`crate::substitute`], Issue #103) for a target the prune
//! could not compensate. A synapse visit resolves its source's fold value
//! ([`crate::stats::source_value`], Issue #134) and calls
//! [`crate::prune::prune_edge`] (Issues #133, #182). Attempts that produce
//! nothing are skipped with a [`crate::blocked::BlockedReason`] and the batch is
//! refilled while unvisited visits remain.
//!
//! An ordering only changes *when* something is tested (Issue #11). Every
//! candidate still passes `creature.validate()`, the sampled screen and full
//! authoritative scoring.
//!
//! The incumbent and every valid candidate in a batch are scored together in
//! one sampled scorer call. Sampled winners are returned for later
//! authoritative promotion; they never become `best.json` here.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};

use neat_core::{CreatureExport, SquashType, creature_to_json, parse_squash_name};
use serde::Serialize;

use crate::blocked::BlockedReason;
use crate::clock::Clock;
use crate::collapse::{CollapseOptions, CollapseSkip, collapse_identity};
use crate::incumbent::sha256_hex;
use crate::merge::{MergeSkip, merge_correlated};
use crate::ordering::{
    EdgeShape, Ordering, OrderingConfig, RankedEdges, explore_key, hidden_order,
    synapse_order_parts,
};
use crate::prune::{
    GroupMember, PruneDetail, PrunedCandidate, prune_edge, prune_edge_uncompensated,
    prune_hidden_group, prune_hidden_neuron, removed_weight,
};
use crate::scorer::{DirectoryScorer, ScorerMode};
use crate::signature::MergeIndex;
use crate::stats::{ActivationStats, source_value};
use crate::substitute::substitute_constant;

/// Separator inside a synapse visit key — ASCII UNIT SEPARATOR, `U+001F`.
///
/// A control character precisely because a neuron UUID is a label: NEAT-AI-core
/// creatures name neurons `input-N`, `output-N`, `h1` or a generated id, and
/// none of those forms can carry an unprintable byte. So a synapse visit key
/// can never be mistaken for — or collide with — a neuron UUID in any keyed
/// store the sweep, the screen coverage or the verdict cache shares (#135).
pub const SYNAPSE_KEY_SEPARATOR: char = '\u{1F}';

/// Leading segment that marks a visit key as an edge rather than a neuron.
pub const SYNAPSE_KEY_TAG: &str = "synapse";

/// The canonical visit key for the edge `from_uuid`→`to_uuid` (Issue #135).
///
/// One key per ordered pair, because NEAT-AI-core rule 26 lets a pair repeat
/// only with distinct roles, and the role of the first edge the incumbent lists
/// for the pair is what [`crate::prune::prune_edge`] then requests.
/// Round-trips through [`parse_synapse_key`].
pub fn synapse_key(from_uuid: &str, to_uuid: &str) -> String {
    format!("{SYNAPSE_KEY_TAG}{SYNAPSE_KEY_SEPARATOR}{from_uuid}{SYNAPSE_KEY_SEPARATOR}{to_uuid}")
}

/// Trailing segment that marks a visit key as the bare deletion of an edge (Issue #309).
pub const BARE_DELETION_KEY_SUFFIX: &str = "bare";

/// The visit key for deleting the edge `from_uuid`→`to_uuid` alone (Issue #309).
///
/// The compensated [`synapse_key`] plus a trailing [`BARE_DELETION_KEY_SUFFIX`]
/// segment. Because the key differs, a screen record or learning filed for the
/// compensated cut never suppresses the bare deletion of the same pair, and the
/// other way round: the two candidates are screened, scored and remembered
/// separately.
///
/// Mixed-version fleets sharing one cache are safe: an older binary parses this
/// key as `None` (its `to` segment contains the separator), so it reads it as a
/// neuron uuid no creature carries and filters it out as not present.
pub fn bare_deletion_key(from_uuid: &str, to_uuid: &str) -> String {
    format!(
        "{}{SYNAPSE_KEY_SEPARATOR}{BARE_DELETION_KEY_SUFFIX}",
        synapse_key(from_uuid, to_uuid)
    )
}

/// `true` only for a well-formed bare-deletion key (Issue #309).
pub fn is_bare_deletion_key(key: &str) -> bool {
    // Three separators, not two: a neuron that happens to be called `bare`
    // makes a compensated key end in the suffix without carrying a segment for it.
    parse_synapse_key(key).is_some()
        && key.matches(SYNAPSE_KEY_SEPARATOR).count() == 3
        && key
            .strip_suffix(BARE_DELETION_KEY_SUFFIX)
            .is_some_and(|head| head.ends_with(SYNAPSE_KEY_SEPARATOR))
}

/// The endpoints of a synapse visit key, or `None` when `key` is not one.
///
/// Accepts both the compensated form ([`synapse_key`]) and the bare-deletion
/// form ([`bare_deletion_key`], Issue #309), returning the same endpoints for
/// either. Fails closed on anything else: a key that is not exactly three
/// separated segments headed by [`SYNAPSE_KEY_TAG`] (optionally followed by the
/// bare suffix) with two non-empty endpoints, so a neuron UUID, a truncated key
/// or a key with some other extra segment never parses as an edge.
pub fn parse_synapse_key(key: &str) -> Option<(&str, &str)> {
    let rest = key.strip_prefix(SYNAPSE_KEY_TAG)?;
    let rest = rest.strip_prefix(SYNAPSE_KEY_SEPARATOR)?;
    let (from_uuid, to_uuid) = rest.split_once(SYNAPSE_KEY_SEPARATOR)?;
    let to_uuid = match to_uuid.split_once(SYNAPSE_KEY_SEPARATOR) {
        Some((to, BARE_DELETION_KEY_SUFFIX)) => to,
        _ => to_uuid,
    };
    if from_uuid.is_empty() || to_uuid.is_empty() || to_uuid.contains(SYNAPSE_KEY_SEPARATOR) {
        return None;
    }
    Some((from_uuid, to_uuid))
}

/// Every edge visit `creature` offers, in synapse order (Issue #309).
///
/// For each distinct ordered pair, its [`synapse_key`], and right after it the
/// [`bare_deletion_key`] when [`EdgeShape::bare_deletable`] holds. The one owner
/// of the edge visit set: presence, coverage and ordering all read it.
pub fn edge_visits(creature: &CreatureExport) -> Vec<String> {
    let shape = EdgeShape::new(creature);
    let mut seen: HashSet<(&str, &str)> = HashSet::new();
    let mut out = Vec::with_capacity(creature.synapses.len());
    for syn in &creature.synapses {
        let (from, to) = (syn.from_uuid.as_str(), syn.to_uuid.as_str());
        if !seen.insert((from, to)) {
            continue;
        }
        out.push(synapse_key(from, to));
        if shape.bare_deletable(from, to) {
            out.push(bare_deletion_key(from, to));
        }
    }
    out
}

/// Every visit `creature` carries: one entry per neuron UUID, one
/// [`synapse_key`] per ordered endpoint pair and one [`bare_deletion_key`] per
/// bare-deletable pair (Issue #136, #309).
///
/// The presence set every still-present filter in [`crate::learnings`] reads.
/// A synapse visit is a visit like any other, so a record keyed by an edge the
/// creature still carries has to survive a filter that only knew hidden-neuron
/// UUIDs — dropped, the edge looks permanently unchecked and the sweep visits
/// it again on every pass forever.
///
/// Typed edges are in it too. The razor refuses to cut one, the sweep still
/// visits it, and the blocked record that visit files is precisely the coverage
/// that stops it being asked again — so the pair it names must read as present.
pub fn present_visits(creature: &CreatureExport) -> HashSet<String> {
    creature
        .neurons
        .iter()
        .map(|n| n.uuid.clone())
        .chain(edge_visits(creature))
        .collect()
}

/// Whether `creature` still carries what the visit key `visit` names (#136).
///
/// The single-visit form of [`present_visits`], for a caller checking one key
/// against a creature that moves under it — a replay applying cuts one at a
/// time, say. The neuron list is consulted first and the endpoints only when it
/// misses, so a key is parsed as an edge only where no neuron carries it.
pub fn visit_present(creature: &CreatureExport, visit: &str) -> bool {
    if creature.neurons.iter().any(|n| n.uuid == visit) {
        return true;
    }
    parse_synapse_key(visit).is_some_and(|(from_uuid, to_uuid)| {
        let present = creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == from_uuid && s.to_uuid == to_uuid);
        // A bare deletion is only offered while the pair is still eligible.
        present
            && (!is_bare_deletion_key(visit)
                || EdgeShape::new(creature).bare_deletable(from_uuid, to_uuid))
    })
}

/// Kind of pruning proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum CandidateKind {
    /// Exact IDENTITY collapse (#5).
    Identity,
    /// Mean-activation ablation (#4).
    Ablation,
    /// Mean-valued constant substitution (#103).
    ///
    /// The path for structure the ablation fails closed on: the neuron becomes
    /// a `constant` and its outgoing edge — role and weight — is preserved.
    Constant,
    /// Structural neighbourhood group ablation (#108).
    ///
    /// A whole chain or low-fan-out branch cut as one proposal, because some
    /// structure is only removable as a group. Screened and scored exactly like
    /// any other candidate.
    Group,
    /// Correlated-neuron merge (#109).
    ///
    /// Two hidden neurons behaved almost identically, so one of them goes and
    /// the other absorbs its downstream contribution.
    Merge,
    /// Single-synapse ablation with bias compensation (#135), or, on a
    /// bare-deletion key, the edge alone with the bias untouched (#309).
    ///
    /// The finest unit the razor cuts: one **edge** goes and the target's bias
    /// absorbs what the source contributed on average, so a candidate can leave
    /// every neuron in place.
    Synapse,
}

impl CandidateKind {
    /// Every candidate kind, in declaration order.
    ///
    /// The set a screen record's `kind` must name when the visit produced a
    /// candidate at all — the positive half of the Issue #202 gate, which
    /// checks that nothing is blocked *and* that every record says what was
    /// proposed instead.
    pub const ALL: [CandidateKind; 6] = [
        Self::Identity,
        Self::Ablation,
        Self::Constant,
        Self::Group,
        Self::Merge,
        Self::Synapse,
    ];
}

/// One valid pruning candidate produced by the sweep.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SweepCandidate {
    /// Hidden neuron that was visited; the first member of a group (#108), or
    /// the synapse visit key for a [`CandidateKind::Synapse`] (#135).
    pub uuid: String,
    /// Every hidden neuron this candidate was asked to cut (Issue #108).
    ///
    /// One entry — [`Self::uuid`] — for a single-neuron candidate, and the
    /// whole neighbourhood, upstream-first, for a group proposal. Always
    /// non-empty and always headed by [`Self::uuid`], so a reader that only
    /// knows about single cuts still names a real visit.
    ///
    /// A [`CandidateKind::Synapse`] holds its **visit key**, not a neuron
    /// (Issue #135): an edge cut names no hidden neuron of its own, and what it
    /// cascades away is the transform's to report. A consumer that needs
    /// neuron uuids — bundle membership in [`crate::promote`], say — must read
    /// the kind, which is why the run does not yet walk edge visits.
    pub members: Vec<String>,
    /// Index in the seeded permutation.
    pub permutation_index: usize,
    /// How the candidate was built.
    pub kind: CandidateKind,
    /// Survivor that absorbed this neuron, for a [`CandidateKind::Merge`] (#109).
    ///
    /// Provenance, not decoration: a merge is the only candidate whose meaning
    /// depends on a *second* neuron, so the pair is what a learnings entry, a
    /// replay or a Rebase check-in has to carry to say what was tried.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub merged_with: Option<String>,
    /// Source endpoint of the cut edge, for a [`CandidateKind::Synapse`] (#135).
    ///
    /// The same provenance contract [`Self::merged_with`] carries for a merge:
    /// [`Self::uuid`] is a visit **key**, not a neuron, so the edge it names has
    /// to travel with the candidate for a replay or a check-in to say what was
    /// cut. `None` — and unserialised — for every other kind.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_uuid: Option<String>,
    /// Destination endpoint of the cut edge, for a [`CandidateKind::Synapse`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to_uuid: Option<String>,
    /// Weight the cut edge carried, for a [`CandidateKind::Synapse`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    /// What the NEAT-AI-core engine did to build this candidate (#182).
    ///
    /// `None` for a candidate Ockham still builds itself — an identity
    /// collapse, a constant substitution, a correlated merge — so a reader can
    /// tell a core rewrite from an Ockham one without guessing at the kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prune: Option<PruneDetail>,
    /// `|weight| × source range` when this is a ranked edge (Issue #308).
    ///
    /// `Some` for a synapse candidate [`crate::ordering::RankedEdges::product`]
    /// ranks on the incumbent it was built from; `None` for every other
    /// candidate. A ranked candidate is screened, scored and accepted alone: the
    /// sampled screen may only reject it as clearly worse, and the full-corpus
    /// score accepts it on any strictly higher score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range_product: Option<f64>,
    /// Cohort file stem (`c000`, …).
    pub stem: String,
    /// Candidate creature.
    #[serde(skip)]
    pub creature: CreatureExport,
}

impl SweepCandidate {
    /// Whether this candidate cuts a whole neighbourhood at once (#108).
    ///
    /// The kind, not the member count: one test for "is this a group?" across
    /// the run, so screen coverage, the bundle pool, the candidate log and the
    /// cohort can never disagree about a candidate.
    pub fn is_group(&self) -> bool {
        self.kind == CandidateKind::Group
    }

    /// Hidden neurons this candidate cuts, upstream-first.
    ///
    /// Never empty: every construction site seeds [`Self::members`] with at
    /// least [`Self::uuid`].
    pub fn cuts(&self) -> &[String] {
        &self.members
    }
}

/// Why one visit produced no candidate, in words and as a code (Issue #103).
///
/// The message names the neuron and the structure, which is what an audit trail
/// needs; the code is what the tally, the screen record and every report count
/// by, which is what a work list needs. Deriving the second from the first by
/// parsing was how a non-finite mean used to hide among the aggregates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blocked {
    /// Stable reason code.
    pub reason: BlockedReason,
    /// Full message, naming the neuron and the structure that blocked it.
    pub detail: String,
}

impl Blocked {
    /// A blocked visit with `reason` and the message `detail`.
    pub fn new(reason: BlockedReason, detail: impl Into<String>) -> Self {
        Self {
            reason,
            detail: detail.into(),
        }
    }
}

impl std::fmt::Display for Blocked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.detail)
    }
}

/// [`SweepSkip::reason`] of a visit a standing full-corpus verdict suppressed.
///
/// Named rather than spelled twice: the run classifies a skip by this exact
/// reason when filing screen coverage (Issue #93).
pub const KNOWN_FAILURE_REASON: &str = "known-failure";

/// A visitation that did not emit a candidate.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SweepSkip {
    /// Hidden neuron UUID, or the synapse visit key (Issue #135).
    pub uuid: String,
    /// Index in the permutation.
    pub permutation_index: usize,
    /// Why it was skipped.
    pub reason: String,
    /// Reason code, or `None` for a standing full-corpus verdict (Issue #103).
    ///
    /// A known failure is not blocked: the cut was proposed, scored and judged,
    /// so it carries no blocked reason and is not counted in the breakdown.
    pub blocked: Option<BlockedReason>,
}

/// Seeded without-replacement walk over every visit (Issue #135).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sweep {
    /// Seed that produced [`Self::order`].
    pub seed: u64,
    /// Named ordering strategy that produced [`Self::order`].
    pub ordering: Ordering,
    /// SHA-256 of `seed`, the ordering name and the ordered visit list.
    pub permutation_identity: String,
    /// Visits in visitation order (Issue #135).
    ///
    /// A permutation of every hidden-neuron UUID **and** every synapse visit
    /// key ([`synapse_key`]) the incumbent carries, so a run is reconstructable
    /// from the identity above: an ordering reprioritises the walk, it never
    /// shrinks it.
    pub order: Vec<String>,
    /// Next index to visit.
    pub next: usize,
    /// Whether coverage-driven unchecked-first selection reordered the tail (#38).
    ///
    /// Recorded so a run is reconstructable: [`Self::permutation_identity`]
    /// covers the pre-reorder order only.
    pub unchecked_first: bool,
    /// Neurons old-corpus verdicts moved to the front of the tail (#88).
    ///
    /// Recorded for the same reason as [`Self::unchecked_first`]: it reorders
    /// the sweep after the identity above is fixed. `0` when the priority is
    /// off, there is no cache, or nothing qualified.
    pub old_corpus_first: usize,
    /// Synapse visits dropped from the walk (Issue #135).
    ///
    /// Recorded for the same reason as the two above: it changes the walk after
    /// the identity is fixed, so a run is only reconstructable if what it put
    /// aside is stated. `0` on a sweep that kept its edge half, which since
    /// Issue #138 is every sweep a **run** builds — only the test-only
    /// `retain_neuron_visits` narrows one now.
    pub synapse_visits_deferred: usize,
}

/// Longest preference list that `Sweep::prefer` applies in place (Issue #334).
///
/// The in-place path does `O(p·n)` comparisons and `O(n)` moves with no heap
/// allocation, so it stays cheap at this size. Longer lists take the hashed pass.
const LINEAR_PREFER_MAX: usize = 16;

/// Claims the preference slots of [`Sweep::prefer`] in one pass (Issue #334).
///
/// Every preference is a slot, in prefer-list order. A visit claims the first
/// still-unclaimed slot holding its uuid, which is the occurrence the
/// per-preference scan it replaced would have taken.
struct PreferSlots<'a> {
    /// Maps a uuid to its earliest unclaimed slot.
    first: HashMap<&'a str, usize>,
    /// Chains the later slots of each uuid (`usize::MAX` ends one).
    next_slot: Vec<usize>,
    /// Slots not yet claimed.
    left: usize,
}

impl<'a> PreferSlots<'a> {
    fn new(uuids: &'a [String]) -> Self {
        // Back to front, so each uuid's chain runs in ascending slot order.
        let mut first = HashMap::with_capacity(uuids.len());
        let mut next_slot = vec![usize::MAX; uuids.len()];
        for (slot, uuid) in uuids.iter().enumerate().rev() {
            if let Some(later) = first.insert(uuid.as_str(), slot) {
                next_slot[slot] = later;
            }
        }
        Self {
            first,
            next_slot,
            left: uuids.len(),
        }
    }

    /// Claim the first unclaimed slot that `visit` matches, if any.
    fn claim(&mut self, visit: &str) -> Option<usize> {
        if self.left == 0 {
            return None;
        }
        let head = self.first.get_mut(visit)?;
        let slot = *head;
        let later = self.next_slot[slot];
        if later == usize::MAX {
            self.first.remove(visit);
        } else {
            *head = later;
        }
        self.left -= 1;
        Some(slot)
    }
}

impl Sweep {
    /// Shuffle the incumbent's visits with `seed` (the random control).
    pub fn new(creature: &CreatureExport, seed: u64) -> Self {
        Self::with_ordering(
            creature,
            &ActivationStats::empty(),
            seed,
            OrderingConfig::default(),
        )
    }

    /// Order the incumbent's visits with `seed` and `cfg` (Issues #11, #135).
    ///
    /// The order is always a permutation of every hidden UUID **and** every
    /// synapse visit key: an ordering reprioritises the sweep, it never shrinks
    /// it. The strategies rank the hidden neurons ([`hidden_order`]); the
    /// synapse keys come from [`crate::ordering::synapse_order`] — the edges
    /// ranked by `|weight| × source range` first (Issue #308), the rest in
    /// explore-key order — and are interleaved deterministically, so no
    /// strategy needs a per-synapse feature vector to mix edges into the walk.
    ///
    /// Under the random control (Issue #316) the unbiased visits of both kinds
    /// — every hidden neuron and every unranked edge — form one stream sorted
    /// by [`explore_key`], so the relative order of any two of them depends
    /// only on their own keys and survives an unrelated topology edit. The
    /// ranked edges are priority: they keep the synapse slots the count-based
    /// interleave gives the head of the synapse list. A ranking strategy's
    /// neuron order is priority too, so it keeps the count-based interleave.
    pub fn with_ordering(
        creature: &CreatureExport,
        stats: &ActivationStats,
        seed: u64,
        cfg: OrderingConfig<'_>,
    ) -> Self {
        let neurons = hidden_order(creature, stats, cfg, seed);
        let (ranked, rest) = synapse_order_parts(creature, stats, seed);
        let order = if cfg.strategy == Ordering::Random {
            interleave_by_key(neurons, ranked, rest, seed)
        } else {
            let mut synapses = ranked;
            synapses.extend(rest);
            interleave_visits(neurons, synapses, interleave_phase(seed))
        };
        // The strategy that actually ranked, so a permutation identity always
        // names the ranking behind it (#107).
        let strategy = cfg.effective_strategy();
        let mut ident = format!(
            "seed={seed}\nordering={}\nrandomQuota={}\n",
            strategy.name(),
            cfg.random_quota
        );
        for visit in &order {
            ident.push_str(visit);
            ident.push('\n');
        }
        Self {
            seed,
            ordering: strategy,
            permutation_identity: sha256_hex(ident.as_bytes()),
            order,
            next: 0,
            unchecked_first: false,
            old_corpus_first: 0,
            synapse_visits_deferred: 0,
        }
    }

    /// Drop every synapse visit from the walk, returning how many went (#135).
    ///
    /// **Test-only.** No run calls it: since Issue #138 the razor screens,
    /// scores and accepts an edge cut like any other visit, so the production
    /// walk is the whole permutation. It stays, behind `cfg(test)`, for the
    /// tests about the **neuron** ladder — identity → merge → ablation →
    /// constant substitution — which narrow a sweep to the half they are about
    /// rather than restating every edge key they never meant to exercise.
    ///
    /// The count is returned rather than discarded: this reorders the walk
    /// after [`Self::permutation_identity`] is hashed, exactly as
    /// [`Self::prefer_unchecked`] and [`Self::prefer`] do, so the caller has to
    /// be able to say what it dropped for the run to stay reconstructable.
    #[cfg(test)]
    pub(crate) fn retain_neuron_visits(&mut self) -> usize {
        let before = self.order.len();
        self.order
            .retain(|visit| parse_synapse_key(visit).is_none());
        self.next = self.next.min(self.order.len());
        self.synapse_visits_deferred = before - self.order.len();
        self.synapse_visits_deferred
    }

    /// Remaining unvisited visits — neurons and synapses alike (#135).
    pub fn remaining(&self) -> usize {
        self.order.len().saturating_sub(self.next)
    }

    /// True when every visit — hidden UUID and synapse key — has been made.
    pub fn exhausted(&self) -> bool {
        self.next >= self.order.len()
    }

    /// Move still-unvisited `uuids` to the front of the remaining order.
    ///
    /// Prefer-list order is preserved. Unknown or already-visited UUIDs are
    /// ignored. Returns how many were actually moved, so a caller reporting the
    /// reordering counts the neurons it moved rather than the ones it asked for.
    ///
    /// Each preference takes the first still-unclaimed occurrence in the
    /// unvisited tail, and the moved visits lead the tail in prefer-list order.
    /// The visited prefix, the unmatched tail and its order are all kept, so the
    /// result is unchanged whichever path runs.
    ///
    /// A list of up to `LINEAR_PREFER_MAX` (16) preferences is applied in place,
    /// with no allocation: each preference finds its first still-untaken match
    /// in the tail, then the matches are moved to the front in one compaction
    /// pass. That costs `O(p·n)` comparisons and `O(n)` moves for `n` visits and
    /// `p` preferences, and avoids the hash map of the longer path. Longer lists
    /// take one pass over the tail with a slot lookup per visit, expected
    /// `O(n + p)` (Issue #334), where the per-preference scan it replaced cost
    /// `O(n·p)`.
    pub fn prefer(&mut self, uuids: &[String]) -> usize {
        if self.next >= self.order.len() || uuids.is_empty() {
            return 0;
        }
        if uuids.len() <= LINEAR_PREFER_MAX {
            return self.prefer_in_place(uuids);
        }
        let mut slots = PreferSlots::new(uuids);
        let mut assigned = Vec::new();
        let taken: Vec<String> = self
            .order
            .extract_if(self.next.., |visit| match slots.claim(visit) {
                Some(slot) => {
                    assigned.push(slot);
                    true
                }
                None => false,
            })
            .collect();
        let moved = taken.len();
        if moved > 0 {
            let mut front: Vec<Option<String>> = vec![None; uuids.len()];
            for (slot, visit) in assigned.into_iter().zip(taken) {
                front[slot] = Some(visit);
            }
            self.order
                .splice(self.next..self.next, front.into_iter().flatten());
        }
        moved
    }

    /// The short-list path of [`Self::prefer`]: find each match, then compact.
    ///
    /// Each preference takes the first tail index holding its uuid that no
    /// earlier preference took, so a repeated uuid takes its next occurrence, as
    /// the per-preference `Vec::remove` did. The taken visits are moved out, the
    /// untaken tail is shifted up over the holes keeping its order, and the taken
    /// visits are written back at `next` in prefer-list order. No heap
    /// allocation: the taken indices and the moved strings live in fixed arrays.
    // SIMPLE-ON-PURPOSE: O(p·n) comparisons, O(n) moves, no allocation; fine up to LINEAR_PREFER_MAX = 16 preferences; upgrade when a profile shows this scan, not the hash, dominating.
    fn prefer_in_place(&mut self, uuids: &[String]) -> usize {
        debug_assert!(uuids.len() <= LINEAR_PREFER_MAX);
        // Tail indices taken, in prefer-list order.
        let mut taken = [0usize; LINEAR_PREFER_MAX];
        let mut moved = 0;
        for u in uuids {
            let hit = (self.next..self.order.len())
                .find(|&i| self.order[i] == *u && !taken[..moved].contains(&i));
            if let Some(i) = hit {
                taken[moved] = i;
                moved += 1;
            }
        }
        if moved == 0 {
            return 0;
        }
        let mut front: [String; LINEAR_PREFER_MAX] = std::array::from_fn(|_| String::new());
        for (slot, &i) in front.iter_mut().zip(&taken[..moved]) {
            *slot = std::mem::take(&mut self.order[i]);
        }
        let holes = &mut taken[..moved];
        holes.sort_unstable();
        // Shift the untaken entries in [next, last hole] up past the holes, keeping their order.
        let last = holes[moved - 1];
        let mut w = last;
        let mut h = moved;
        for r in (self.next..=last).rev() {
            if h > 0 && holes[h - 1] == r {
                h -= 1;
                continue;
            }
            self.order.swap(r, w);
            w -= 1;
        }
        for (k, visit) in front.into_iter().take(moved).enumerate() {
            self.order[self.next + k] = visit;
        }
        moved
    }

    /// Partition the unvisited tail into unchecked-first, then stalest-first (#38).
    ///
    /// The tail becomes two blocks, and every UUID stays in exactly one of them:
    ///
    /// - **A** — UUIDs with no current-epoch screen record. Its order alternates
    ///   two streams (Issue #316), starting with the first: the **priority**
    ///   stream is block A in its incoming order (the ordering strategy, with
    ///   any prior-corpus preference already applied), and the **age** stream is
    ///   block A sorted never-visited first, then longest-unvisited by
    ///   `last_seen`, ties by [`crate::ordering::explore_key`]. Half the slots
    ///   therefore go to age, so neither a ranked prefix nor old-corpus wins can
    ///   monopolise the unchecked block. Each visit appears once.
    /// - **B** — UUIDs in `screened`, ordered by `oldest_first`
    ///   ([`crate::learnings::oldest_screened_first`]); any not named there keep
    ///   their ordering-strategy order behind the ones that are.
    ///
    /// `last_seen` maps a visit key to the latest unix time it was screened in
    /// **any** corpus epoch. It is scheduling evidence only: it never moves a
    /// visit into block B and never drops one, so an old-corpus screen does not
    /// count as current coverage. An empty map degrades the age stream to
    /// explore-key order.
    ///
    /// This reprioritises the sweep, it never shrinks it: the result is a
    /// permutation of the same tail, so a run that exhausts block A rolls
    /// straight into re-screening the stalest neurons instead of stopping.
    /// Already-visited entries and [`Self::permutation_identity`] are untouched.
    pub fn prefer_unchecked(
        &mut self,
        screened: &HashSet<String>,
        oldest_first: &[String],
        last_seen: &HashMap<String, u64>,
    ) {
        self.unchecked_first = true;
        if self.next >= self.order.len() {
            return;
        }
        let tail = self.order.split_off(self.next);
        let (priority, mut deferred): (Vec<String>, Vec<String>) =
            tail.into_iter().partition(|uuid| !screened.contains(uuid));
        let mut unchecked = self.explore_blend(priority, last_seen);
        let staleness: HashMap<&str, usize> = oldest_first
            .iter()
            .enumerate()
            .map(|(i, uuid)| (uuid.as_str(), i))
            .collect();
        // Stable, so an unranked screened uuid keeps its strategy order last.
        deferred.sort_by_key(|uuid| staleness.get(uuid.as_str()).copied().unwrap_or(usize::MAX));
        self.order.append(&mut unchecked);
        self.order.append(&mut deferred);
    }

    /// Alternate `priority` with its age order, priority first (Issue #316).
    ///
    /// The age order is never visited in any epoch first, then longest
    /// unvisited by `last_seen`, ties by [`crate::ordering::explore_key`]; with
    /// an empty `last_seen` that is plain corpus-seeded explore-key order. Half
    /// the slots go to each, so a persistent ranked prefix or old-corpus wins
    /// cannot take a whole short budget. A permutation of `priority`.
    fn explore_blend(
        &self,
        priority: Vec<String>,
        last_seen: &HashMap<String, u64>,
    ) -> Vec<String> {
        let mut age = priority.clone();
        // `None` (never visited in any epoch) sorts before every `Some` time.
        age.sort_by_cached_key(|v| {
            (
                last_seen.get(v).copied(),
                crate::ordering::explore_key(self.seed, v),
                v.clone(),
            )
        });
        crate::ordering::blend(age, &priority, 0.5)
    }

    /// Reserve bounded corpus-seeded exploration without unchecked-first (#316).
    ///
    /// The unchecked-first layer is the only other place that gives the age
    /// stream slots, and it is off with `--unchecked-first=false` and by
    /// default without a learnings cache. Without it a persistent ranked prefix
    /// (#308) or a run of old-corpus wins leads the walk, and a short budget
    /// never reaches past it. This takes the same turns between the unvisited
    /// tail in its incoming order and its age order, so half the slots reach
    /// visits the priority order would not, however long its prefix. `last_seen`
    /// orders the age slots when a cache supplies it; without one they follow
    /// the corpus-seeded explore-key order, which a new corpus changes.
    ///
    /// A permutation of the tail: it never drops a visit and leaves
    /// [`Self::permutation_identity`] and [`Self::unchecked_first`] untouched,
    /// since no screen record is read. Scoring and acceptance are unaffected.
    pub fn prefer_exploration(&mut self, last_seen: &HashMap<String, u64>) {
        if self.next >= self.order.len() {
            return;
        }
        let tail = self.order.split_off(self.next);
        let mut blended = self.explore_blend(tail, last_seen);
        self.order.append(&mut blended);
    }

    /// Move the unvisited tail's entries that `visited` holds behind the rest.
    ///
    /// Selection only; used when unchecked-first is off so a rebuilt sweep does
    /// not re-walk what this run already reached (Issue #316). A stable
    /// partition of `order[next..]`: keys not in `visited` come first, keys in
    /// it after, each group keeping its current relative order. It is a
    /// permutation and never drops a visit. Returns how many were deferred.
    pub fn defer_visited(&mut self, visited: &HashSet<String>) -> usize {
        if self.next >= self.order.len() || visited.is_empty() {
            return 0;
        }
        let tail = self.order.split_off(self.next);
        let (mut fresh, mut seen): (Vec<String>, Vec<String>) =
            tail.into_iter().partition(|uuid| !visited.contains(uuid));
        let deferred = seen.len();
        self.order.append(&mut fresh);
        self.order.append(&mut seen);
        deferred
    }

    /// Build up to `size` valid candidates, refilling past skips.
    ///
    /// The merge-free control: correlated-neuron merging (#109) proposes
    /// nothing here. Use [`Self::fill_batch_avoiding`] with a populated
    /// [`MergeIndex`] to include it.
    pub fn fill_batch(
        &mut self,
        incumbent: &CreatureExport,
        stats: &ActivationStats,
        size: usize,
    ) -> (Vec<SweepCandidate>, Vec<SweepSkip>) {
        self.fill_batch_avoiding(incumbent, stats, MergeIndex::empty(), size, &HashSet::new())
    }

    /// [`Self::fill_batch`] with merge proposals, skipping UUIDs in `avoid`.
    ///
    /// Tags confer no exemption (#63): every hidden neuron is a candidate,
    /// tagged or not, and the only skips are known failures plus the reasons
    /// proposing a candidate reports for itself.
    pub fn fill_batch_avoiding(
        &mut self,
        incumbent: &CreatureExport,
        stats: &ActivationStats,
        merges: &MergeIndex,
        size: usize,
        avoid: &HashSet<String>,
    ) -> (Vec<SweepCandidate>, Vec<SweepSkip>) {
        self.fill(incumbent, stats, merges, size, avoid, false)
    }

    /// [`Self::fill_batch_avoiding`], but a ranked edge is a batch of its own.
    ///
    /// A visit that is a synapse key [`RankedEdges::product`] ranks on the
    /// incumbent is never batched with anything else (Issue #308): when the
    /// batch already holds a candidate the walk stops **without consuming** that
    /// visit, so it heads the next batch; when the batch is empty the edge is
    /// proposed and, if that produced a candidate, the batch ends there — one
    /// candidate. A ranked visit that is blocked files its skip and the walk
    /// continues as usual.
    ///
    /// One edge at a time means its own screen and its own full cohort: no other
    /// candidate competes with it for a slot, and no losing edge hides behind a
    /// winner. That matters because its gain is one synapse of complexity, which
    /// only an uncrowded full-corpus score can see.
    pub fn fill_batch_ranked_alone(
        &mut self,
        incumbent: &CreatureExport,
        stats: &ActivationStats,
        merges: &MergeIndex,
        size: usize,
        avoid: &HashSet<String>,
    ) -> (Vec<SweepCandidate>, Vec<SweepSkip>) {
        self.fill(incumbent, stats, merges, size, avoid, true)
    }

    /// The one loop behind both fill methods; see [`Self::fill_batch_ranked_alone`].
    fn fill(
        &mut self,
        incumbent: &CreatureExport,
        stats: &ActivationStats,
        merges: &MergeIndex,
        size: usize,
        avoid: &HashSet<String>,
        ranked_alone: bool,
    ) -> (Vec<SweepCandidate>, Vec<SweepSkip>) {
        let mut candidates = Vec::new();
        let mut skips = Vec::new();
        // Built on the first synapse visit only, then reused for the whole call.
        let mut edges: Option<RankedEdges> = None;
        while candidates.len() < size && !self.exhausted() {
            let permutation_index = self.next;
            let uuid = self.order[permutation_index].clone();
            // Only a search-loop fill ranks anything: the coverage tail files
            // screen records and full-scores nothing, so every visit there keeps
            // the ordinary screen and the batches are filled as they always were.
            let ranked = if ranked_alone {
                parse_synapse_key(&uuid).and_then(|(from, to)| {
                    edges
                        .get_or_insert_with(|| RankedEdges::new(incumbent, stats))
                        .product(from, to)
                })
            } else {
                None
            };
            let alone = ranked_alone && ranked.is_some() && !avoid.contains(&uuid);
            if alone && !candidates.is_empty() {
                // It heads the next batch, so the visit is not consumed.
                break;
            }
            self.next += 1;
            if avoid.contains(&uuid) {
                skips.push(SweepSkip {
                    uuid,
                    permutation_index,
                    reason: KNOWN_FAILURE_REASON.into(),
                    blocked: None,
                });
                continue;
            }
            match propose(incumbent, stats, merges, &uuid) {
                Ok(proposed) => {
                    let stem = format!("c{:03}", candidates.len());
                    candidates.push(SweepCandidate {
                        members: vec![uuid.clone()],
                        uuid,
                        permutation_index,
                        kind: proposed.kind,
                        merged_with: proposed.merged_with,
                        from_uuid: proposed.from_uuid,
                        to_uuid: proposed.to_uuid,
                        weight: proposed.weight,
                        prune: proposed.prune,
                        range_product: ranked,
                        stem,
                        creature: proposed.creature,
                    });
                    if alone {
                        break;
                    }
                }
                Err(blocked) => skips.push(SweepSkip {
                    uuid,
                    permutation_index,
                    reason: blocked.detail,
                    blocked: Some(blocked.reason),
                }),
            }
        }
        (candidates, skips)
    }
}

/// The seed's offset into the interleave pattern, a fraction in `[0, 1)` (#135).
///
/// Drawn from the seed alone, so the mix is reproducible from the recorded
/// permutation identity and moves when the seed does.
fn interleave_phase(seed: u64) -> f64 {
    // The same SplitMix64 finaliser the orderings use, folded to a fraction:
    // the raw seed's low bits are not evenly spread, and a `seed % 100` phase
    // would give consecutive seeds neighbouring mixes.
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Mix `synapses` into `neurons` at an even rate, preserving both orders (#135).
///
/// Both input orders survive intact — the strategy's neuron ranking is not
/// reshuffled by the presence of edges, and neither list is truncated — so the
/// result is a permutation of every visit the incumbent has.
///
/// `phase` is the seed's say in *where* the edges land, and it is what stops
/// the mix having a fixed shape: without it the very first slot would go to a
/// synapse for every seed and every creature, so the top-ranked hidden neuron
/// (#107) could never be visited first. It is a fraction in `[0, 1)`, so the
/// even rate itself is unchanged — only the offset the pattern starts from.
fn interleave_visits(neurons: Vec<String>, synapses: Vec<String>, phase: f64) -> Vec<String> {
    let pattern = interleave_pattern(neurons.len(), synapses.len(), phase);
    let (mut neurons, mut synapses) = (neurons.into_iter(), synapses.into_iter());
    pattern
        .into_iter()
        .filter_map(|take_synapse| {
            if take_synapse {
                synapses.next()
            } else {
                neurons.next()
            }
        })
        .collect()
}

/// Which slots of a `neurons + synapses` walk [`interleave_visits`] gives a
/// synapse (`true`) and which a neuron (`false`) (#135).
fn interleave_pattern(neurons: usize, synapses: usize, phase: f64) -> Vec<bool> {
    let total = neurons + synapses;
    if neurons == 0 || synapses == 0 {
        return vec![synapses > 0; total];
    }
    let quota = synapses as f64 / total as f64;
    let mut out = Vec::with_capacity(total);
    let (mut at_neuron, mut at_synapse) = (0usize, 0usize);
    while out.len() < total {
        let take_synapse = at_synapse < synapses
            && (at_neuron >= neurons
                || (at_synapse as f64 + phase) < quota * (out.len() + 1) as f64);
        if take_synapse {
            at_synapse += 1;
        } else {
            at_neuron += 1;
        }
        out.push(take_synapse);
    }
    out
}

/// The random-control walk: ranked edges in their synapse slots, every other
/// slot from one explore-key stream (Issue #316).
///
/// `neurons` and `rest` are the random hidden order and the unranked synapse
/// tail. They are merged into one stream sorted by
/// `(explore_key(seed, visit), visit)`, so the relative order of two unbiased
/// visits — whatever their kinds — depends only on their own keys: removing an
/// unrelated neuron or edge never reorders the survivors. `ranked` is the
/// #308 priority prefix and takes the first `ranked.len()` synapse slots of the
/// count-based [`interleave_pattern`], exactly where the head of the synapse
/// list landed before. The result is a permutation of all three inputs.
fn interleave_by_key(
    neurons: Vec<String>,
    ranked: Vec<String>,
    rest: Vec<String>,
    seed: u64,
) -> Vec<String> {
    let mut unbiased = neurons;
    let n_neurons = unbiased.len();
    let n_synapses = ranked.len() + rest.len();
    unbiased.extend(rest);
    unbiased.sort_by_cached_key(|visit| (explore_key(seed, visit), visit.clone()));
    let pattern = interleave_pattern(n_neurons, n_synapses, interleave_phase(seed));
    let (mut ranked, mut unbiased) = (ranked.into_iter().peekable(), unbiased.into_iter());
    pattern
        .into_iter()
        .filter_map(|synapse_slot| {
            if synapse_slot && ranked.peek().is_some() {
                ranked.next()
            } else {
                unbiased.next()
            }
        })
        .collect()
}

/// Whether `uuid` carries an `IDENTITY` squash — an exact-fold opportunity.
///
/// Shared with the orderings (#107) so one place decides what counts as an
/// identity neuron, including that an unparsable squash name does not.
pub(crate) fn is_identity(creature: &CreatureExport, uuid: &str) -> bool {
    creature.neurons.iter().any(|n| {
        n.uuid == uuid
            && parse_squash_name(n.squash.as_deref().unwrap_or("IDENTITY"))
                .is_ok_and(|s| s == SquashType::Identity)
    })
}

/// One candidate the sweep built, and what built it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Proposed {
    /// How the candidate was built.
    pub kind: CandidateKind,
    /// Survivor for a [`CandidateKind::Merge`]; `None` for every other kind.
    pub merged_with: Option<String>,
    /// Source endpoint for a [`CandidateKind::Synapse`]; `None` otherwise (#135).
    pub from_uuid: Option<String>,
    /// Destination endpoint for a [`CandidateKind::Synapse`]; `None` otherwise.
    pub to_uuid: Option<String>,
    /// Weight the cut edge carried, for a [`CandidateKind::Synapse`].
    pub weight: Option<f64>,
    /// What the core engine did, for a candidate it built (#182).
    pub prune: Option<PruneDetail>,
    /// Validated candidate creature.
    pub creature: CreatureExport,
}

impl Proposed {
    fn of(kind: CandidateKind, creature: CreatureExport) -> Self {
        Self {
            kind,
            merged_with: None,
            from_uuid: None,
            to_uuid: None,
            weight: None,
            prune: None,
            creature,
        }
    }

    /// A candidate the NEAT-AI-core pruning engine built, with its report (#182).
    fn pruned(kind: CandidateKind, built: PrunedCandidate) -> Self {
        Self {
            prune: Some(built.detail),
            ..Self::of(kind, built.creature)
        }
    }
}

/// The first merge proposal for `uuid` that builds a valid candidate (#109).
///
/// Proposals arrive strongest-correlation first, and most of a forest-heavy
/// creature's pairs are structurally unmergeable, so the strongest partner is
/// tried first and the rest are fallbacks rather than a search.
fn propose_merge(
    incumbent: &CreatureExport,
    merges: &MergeIndex,
    uuid: &str,
) -> Result<Proposed, Option<MergeRefusal>> {
    let mut refusal: Option<MergeRefusal> = None;
    for proposal in merges.for_removed(uuid) {
        match merge_correlated(incumbent, &proposal.survivor_uuid, uuid, proposal.relation) {
            Ok(merge) => {
                return Ok(Proposed {
                    merged_with: Some(proposal.survivor_uuid.clone()),
                    ..Proposed::of(CandidateKind::Merge, merge.creature)
                });
            }
            // Kept, not dropped: a run where every merge proposal fails on the
            // same structure must be able to say so rather than reporting only
            // whatever the fallback path went on to complain about. The
            // strongest partner's reason is the one named; the weaker partners
            // are counted, so a reader can tell one refusal from twenty.
            Err(skip) => match &mut refusal {
                None => {
                    refusal = Some(MergeRefusal {
                        first: skip,
                        others: 0,
                    });
                }
                Some(seen) => seen.others += 1,
            },
        };
    }
    Err(refusal)
}

/// Why every merge proposal for one visited neuron was refused (#109).
///
/// `first` is the strongest-correlation partner's reason — the one an operator
/// would act on — and `others` counts the weaker partners refused behind it, so
/// the report distinguishes a single unmergeable pair from a neuron nothing
/// will merge with.
struct MergeRefusal {
    first: MergeSkip,
    others: usize,
}

impl fmt::Display for MergeRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.others {
            0 => write!(f, "{}", self.first),
            n => write!(f, "{} (and {n} weaker partner(s) refused)", self.first),
        }
    }
}

/// Append the rungs the neuron ladder skipped to `blocked`, when it skipped any.
///
/// The reason that classifies the visit is the one that actually stopped the
/// razor — never a rung the shape simply did not suit — but the exact collapse
/// and the merge are named beside it so a blocked record says what else was
/// tried rather than silently losing it.
fn with_skipped_rungs(
    mut blocked: Blocked,
    collapse: Option<CollapseSkip>,
    merge: Option<MergeRefusal>,
) -> Blocked {
    if let Some(refusal) = collapse {
        blocked.detail = format!("{}; collapse: {refusal}", blocked.detail);
    }
    if let Some(refusal) = merge {
        blocked.detail = format!("{}; merge: {refusal}", blocked.detail);
    }
    blocked
}

/// The candidate that cuts the edge `from_uuid`→`to_uuid`, or why not (#135).
///
/// The source's fold value comes from the one resolver
/// ([`crate::stats::source_value`]), so a hidden, `constant` or input source is
/// asked for its value the same way. A source that resolves to nothing is
/// **not** a refusal since Issue #199: the request goes to core carrying no
/// statistic at all, core cuts the edge and names the target it could not
/// compensate under `no-statistics`, and the approximate candidate that comes
/// back is screened and scored like any other. Every refusal is now the one
/// [`crate::prune::prune_edge`] reports from core, under its own reason code.
///
/// An `input-N`-sourced edge is an ordinary candidate since Issue #182: the
/// shared engine names an edge by its `(from, to, role)` triple, so an edge out
/// of an observation — and a typed role into an `IF` — is cut rather than
/// refused as it was under Issue #133.
///
/// Nothing here weighs the edge: no weight, magnitude or contribution threshold
/// decides eligibility, because only the full-corpus scorer accepts.
fn propose_synapse(
    incumbent: &CreatureExport,
    stats: &ActivationStats,
    from_uuid: &str,
    to_uuid: &str,
) -> Result<Proposed, Blocked> {
    let source = source_value(incumbent, stats, from_uuid).map(|s| s.value);
    let measured = stats
        .by_uuid(from_uuid)
        .or_else(|| stats.input_by_uuid(from_uuid));
    match prune_edge(incumbent, from_uuid, to_uuid, source, measured) {
        Ok(built) => Ok(Proposed {
            from_uuid: Some(from_uuid.to_string()),
            to_uuid: Some(to_uuid.to_string()),
            weight: Some(removed_weight(incumbent, &built.detail.removed_synapses)),
            ..Proposed::pruned(CandidateKind::Synapse, built)
        }),
        Err(e) => Err(Blocked::new(e.blocked_reason(), e.to_string())),
    }
}

/// The candidate that deletes the edge `from_uuid`→`to_uuid` and nothing else (#309).
///
/// Built by core with no statistic ([`prune_edge_uncompensated`]): no bias
/// change, and core's own cleanup and Ockham's validation guard still run.
/// Blocked unless [`EdgeShape::bare_deletable`] holds, so the typed,
/// discontinuous, aggregate, last-inward-synapse and stranded-source shapes stay
/// on the paths they already have.
fn propose_bare_synapse(
    incumbent: &CreatureExport,
    from_uuid: &str,
    to_uuid: &str,
) -> Result<Proposed, Blocked> {
    if !EdgeShape::new(incumbent).bare_deletable(from_uuid, to_uuid) {
        return Err(Blocked::new(
            BlockedReason::Other,
            format!("{from_uuid} -> {to_uuid} is not a bare-deletable edge"),
        ));
    }
    match prune_edge_uncompensated(incumbent, from_uuid, to_uuid) {
        Ok(built) => Ok(Proposed {
            from_uuid: Some(from_uuid.to_string()),
            to_uuid: Some(to_uuid.to_string()),
            weight: Some(removed_weight(incumbent, &built.detail.removed_synapses)),
            ..Proposed::pruned(CandidateKind::Synapse, built)
        }),
        Err(e) => Err(Blocked::new(e.blocked_reason(), e.to_string())),
    }
}

pub(crate) fn propose(
    incumbent: &CreatureExport,
    stats: &ActivationStats,
    merges: &MergeIndex,
    uuid: &str,
) -> Result<Proposed, Blocked> {
    // An edge visit is its own ladder: there is no identity collapse, merge or
    // constant substitution for a synapse, so it never enters the neuron one.
    //
    // A listed neuron wins the tie. Nothing in NEAT-AI-core forbids a creature
    // naming a neuron with the separator this key format uses, and a neuron
    // routed into the edge ladder would be a cut nothing asked for — so the
    // incumbent's own neuron list decides, not the shape of the string.
    if let Some((from_uuid, to_uuid)) = parse_synapse_key(uuid)
        && !incumbent.neurons.iter().any(|n| n.uuid == uuid)
    {
        if is_bare_deletion_key(uuid) {
            return propose_bare_synapse(incumbent, from_uuid, to_uuid);
        }
        return propose_synapse(incumbent, stats, from_uuid, to_uuid);
    }
    // The exact collapse is the best candidate where the shape allows it. A
    // refusal — a cost increase, a typed edge out, a self-loop, an aggregate
    // target — ends this rung and no more: the ladder below does not need the
    // exact rewrite, and since Issue #199 it does not need a measured mean
    // either, so the visit carries on down it rather than stopping here. The
    // refusal is kept rather than dropped: if the whole ladder ends in a
    // blocked visit, the record should still say which rungs were refused and
    // why.
    let mut collapse = None;
    if is_identity(incumbent, uuid) {
        match collapse_identity(incumbent, uuid, CollapseOptions::default()) {
            Ok(c) => return Ok(Proposed::of(CandidateKind::Identity, c.creature)),
            Err(skip) => collapse = Some(skip),
        }
    }
    // A merge removes a whole neuron and compensates through a partner that is
    // already carrying the same behaviour, so it is tried ahead of folding this
    // neuron's activation down to its own mean (#109).
    let merge = match propose_merge(incumbent, merges, uuid) {
        Ok(merged) => return Ok(merged),
        Err(skip) => skip,
    };
    // No measured mean is no longer a refusal (Issue #199): core is asked for
    // the cut carrying no statistic, prunes what it can prove from the
    // structure alone and names the rest as uncompensated, and the approximate
    // candidate that comes back is screened like any other. Only the
    // constant-substitution rung below still needs a mean, because a constant
    // is a value and there is none to write.
    //
    // A mean that is not finite is no statistic either, and is filtered here
    // for the same reason [`crate::stats::source_value`] filters one on the
    // edge ladder: one measurement must not give a neuron visit and an edge
    // visit opposite outcomes. What is left for core to refuse as
    // `NonFiniteStatistic` is a direct caller defect, never a sweep visit.
    let mean = stats
        .by_uuid(uuid)
        .map(|s| s.mean)
        .filter(|mean| mean.is_finite());
    let substitute = || mean.map(|m| substitute_constant(incumbent, uuid, m));
    let refusal = match prune_hidden_neuron(incumbent, uuid, mean, stats.by_uuid(uuid)) {
        // Every target that read the neuron got the removal back as a bias
        // fold, so there is nothing an edge-preserving substitution would
        // improve on.
        Ok(built) if built.fully_compensated() => {
            return Ok(Proposed::pruned(CandidateKind::Ablation, built));
        }
        // A target that aggregates its inward terms cannot absorb a fold: core
        // still builds a valid candidate, but it loses the term outright.
        // Keeping the edge and constant-folding the source preserves the
        // target's arity (Issue #103), so it is the candidate the razor prefers
        // — and the core prune stands when there is no substitution to make.
        // Neither is a fallback rewrite: they are two different candidates, one
        // engine each, and the scorer alone accepts.
        Ok(built) => {
            return Ok(match substitute() {
                Some(Ok(s)) => Proposed::of(CandidateKind::Constant, s.creature),
                Some(Err(_)) | None => Proposed::pruned(CandidateKind::Ablation, built),
            });
        }
        Err(e) => e,
    };
    // Core returned no creature at all, so there is nothing to screen. The
    // constant substitution is still worth trying — it removes no neuron the
    // engine refused to remove — and when it cannot be built either, the
    // reason reported is the one that actually stopped the razor.
    match substitute() {
        Some(Ok(s)) => Ok(Proposed::of(CandidateKind::Constant, s.creature)),
        Some(Err(substitution)) => Err(with_skipped_rungs(
            Blocked::new(
                substitution.blocked_reason(),
                format!("{refusal}; constant substitution: {substitution}"),
            ),
            collapse,
            merge,
        )),
        // No mean, so there was no substitution rung to take: what core
        // reported is the whole story.
        None => Err(with_skipped_rungs(
            Blocked::new(refusal.blocked_reason(), refusal.to_string()),
            collapse,
            merge,
        )),
    }
}

/// Build the group candidate that cuts every neuron of `members` (Issue #108).
///
/// The whole [`crate::prune::PrunedCandidate`] comes back, not just the
/// creature: its [`crate::prune::PruneDetail`] names every neuron the transform
/// removed and says which were the requested group cuts and which the cleanup
/// cascade stranded, which is what a run has to record about a group it
/// proposes.
///
/// The same request [`propose`] makes for one neuron, made for each member in
/// turn against the creature the last one returned. A member without a measured
/// mean carries no statistic to core rather than blocking the group (Issue
/// #199) — core prunes it uncompensated and names what it could not compensate
/// — and every refusal is the one [`crate::prune::prune_hidden_group`] reports
/// from core.
///
/// Building a group is not accepting one: the candidate goes through the same
/// sampled screen and the same full-corpus scoring as every other proposal.
pub(crate) fn propose_group(
    incumbent: &CreatureExport,
    stats: &ActivationStats,
    members: &[String],
) -> Result<PrunedCandidate, Blocked> {
    let cuts: Vec<GroupMember> = members
        .iter()
        .map(|uuid| GroupMember {
            uuid: uuid.clone(),
            // Absent, or measured but not a finite number — the same filter
            // [`propose`] applies, so one measurement cannot give a lone cut
            // and a group cut opposite outcomes (Issue #199).
            mean: stats
                .by_uuid(uuid)
                .map(|s| s.mean)
                .filter(|mean| mean.is_finite()),
        })
        .collect();
    prune_hidden_group(incumbent, &cuts)
        .map_err(|e| Blocked::new(e.blocked_reason(), format!("group: {e}")))
}

/// One sampled winner. Not an acceptance.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SampledWinner {
    /// Candidate that beat the sampled incumbent.
    pub candidate: SweepCandidate,
    /// Sampled candidate score.
    pub score: f64,
    /// Sampled incumbent score from the same call.
    pub baseline_score: f64,
    /// `score - baseline_score`.
    pub delta: f64,
}

/// One candidate the sampled screen did not promote.
///
/// Carries the [`CandidateKind`] so screen-coverage records match the kind the
/// verdict cache stores (Issue #36); the losing candidate creature itself is
/// dropped because nothing downstream scores it again.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenedLoser {
    /// Hidden neuron that was screened, or the synapse visit key (#135).
    pub uuid: String,
    /// How the candidate was built.
    pub kind: CandidateKind,
    /// Survivor that absorbed it, for a [`CandidateKind::Merge`] (#109).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub merged_with: Option<String>,
    /// Sampled Δ against the incumbent scored in the same call.
    pub delta: f64,
    /// What the NEAT-AI-core engine did to build it (#182), when it did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prune: Option<PruneDetail>,
    /// Ladder stage that ended it; `0` for the fixed-rate control (#104).
    pub stage: usize,
    /// Why it ended (#104).
    pub reason: ScreenRejection,
}

/// Why a screened candidate went no further (Issue #104).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ScreenRejection {
    /// The sampled Δ was at or below `-reject_margin` — clearly worse.
    ClearlyWorse,
    /// The promotion stage's sampled Δ did not clear `--screen-threshold`.
    BelowThreshold,
}

/// Outcome of one sampled screen. Never writes `best.json`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenOutcome {
    /// Sample rate.
    pub sample_rate: f64,
    /// Sample phase.
    pub sample_phase: u64,
    /// Sampled incumbent score.
    pub baseline_score: f64,
    /// Candidates that beat the sampled incumbent by `threshold`.
    pub winners: Vec<SampledWinner>,
    /// Candidates that did not.
    pub losers: Vec<ScreenedLoser>,
    /// Records the scorer read, summed over the cohort including the incumbent.
    ///
    /// The scorer reports records per creature; the cohort cost is that figure
    /// across every creature it scored, which is what a ladder stage's price
    /// has to be measured in (#104).
    pub records_scored: u64,
    /// Wall time of the scorer call (ms).
    pub screen_ms: u64,
    /// Candidates scored per second.
    pub candidates_per_sec: f64,
    /// Extrapolated ms to finish the remaining permutation at this rate.
    pub estimated_full_sweep_ms: u64,
}

/// Parameters for [`screen_batch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenConfig<'a> {
    /// Sample rate in `(0, 1)`.
    pub sample_rate: f64,
    /// Sample phase.
    pub sample_phase: u64,
    /// Sampled Δscore required to promote (`delta > threshold`).
    pub threshold: f64,
    /// Sampled Δscore a ranked edge must exceed (`delta > ranked_threshold`).
    ///
    /// Applies to a candidate whose [`SweepCandidate::range_product`] is `Some`
    /// (Issue #308). Its gain is one synapse of complexity, which a sample
    /// cannot see, so this sits below zero: the screen only rejects an edge the
    /// sample shows clearly worse.
    pub ranked_threshold: f64,
    /// Unvisited neurons remaining after this batch (for sweep ETA).
    pub remaining_after: usize,
    /// Directory that receives `baseline.json` and candidate files.
    pub dir: &'a Path,
}

/// Score the incumbent and `candidates` in one sampled scorer cohort.
///
/// Writes into [`ScreenConfig::dir`] and does **not** touch `best.json`.
///
/// `clock` times the cohort: `screen_ms` is what the run prices a screening
/// batch from, so it is read from the run's own time source (#214) rather than
/// the wall clock directly.
pub fn screen_batch(
    clock: &dyn Clock,
    scorer: &dyn DirectoryScorer,
    training_dir: &Path,
    incumbent: &CreatureExport,
    candidates: Vec<SweepCandidate>,
    cfg: ScreenConfig<'_>,
) -> Result<ScreenOutcome, String> {
    std::fs::create_dir_all(cfg.dir).map_err(|e| format!("{}: {e}", cfg.dir.display()))?;
    let baseline_json =
        creature_to_json(incumbent).map_err(|e| format!("serialise incumbent: {e}"))?;
    std::fs::write(cfg.dir.join("baseline.json"), baseline_json)
        .map_err(|e| format!("baseline.json: {e}"))?;
    for c in &candidates {
        let json = creature_to_json(&c.creature).map_err(|e| format!("{}: {e}", c.uuid))?;
        std::fs::write(cfg.dir.join(format!("{}.json", c.stem)), json)
            .map_err(|e| format!("{}: {e}", c.stem))?;
    }
    let mode = ScorerMode::Sample {
        rate: cfg.sample_rate,
        phase: cfg.sample_phase,
    };
    let started = clock.now();
    let results = scorer
        .score_directory(cfg.dir, training_dir, mode)
        .map_err(|e| e.to_string())?;
    let screen_ms = clock.ms_since(started);
    let baseline = results
        .get("baseline")
        .ok_or_else(|| "screen: scorer returned no `baseline` entry".to_string())?;
    let n = candidates.len();
    let candidates_per_sec = if screen_ms == 0 {
        n as f64
    } else {
        n as f64 * 1000.0 / screen_ms as f64
    };
    let batches_left = if n == 0 {
        0
    } else {
        cfg.remaining_after.div_ceil(n)
    };
    let estimated_full_sweep_ms = screen_ms.saturating_mul(batches_left as u64);

    let mut winners = Vec::new();
    let mut losers = Vec::new();
    // Summed from what each creature's result actually reports, never
    // extrapolated from the incumbent's: the economics of a ladder rung rest on
    // this figure, and an assumed record count would be a guess wearing the
    // costume of a measurement (#104).
    let mut records_scored = baseline.record_count;
    for c in candidates {
        let result = results.get(&c.stem).ok_or_else(|| {
            format!(
                "screen: scorer returned no entry for candidate stem `{}`",
                c.stem
            )
        })?;
        records_scored = records_scored.saturating_add(result.record_count);
        let delta = result.score - baseline.score;
        let ranked = c.range_product.is_some();
        let floor = if ranked {
            cfg.ranked_threshold
        } else {
            cfg.threshold
        };
        if delta > floor {
            winners.push(SampledWinner {
                candidate: c,
                score: result.score,
                baseline_score: baseline.score,
                delta,
            });
        } else {
            losers.push(ScreenedLoser {
                uuid: c.uuid,
                kind: c.kind,
                merged_with: c.merged_with,
                prune: c.prune,
                delta,
                stage: 0,
                reason: if ranked {
                    ScreenRejection::ClearlyWorse
                } else {
                    ScreenRejection::BelowThreshold
                },
            });
        }
    }
    Ok(ScreenOutcome {
        sample_rate: cfg.sample_rate,
        sample_phase: cfg.sample_phase,
        baseline_score: baseline.score,
        winners,
        losers,
        records_scored,
        screen_ms,
        candidates_per_sec,
        estimated_full_sweep_ms,
    })
}

/// Directory used for one screen cohort.
pub fn screen_dir(workspace: &Path, batch: u64) -> PathBuf {
    workspace.join(format!("screen-{batch}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baseline::fake::ScriptedScorer;
    use crate::clock::SystemClock;
    use crate::fixtures::{creature, neuron, synapse};
    use crate::incumbent::validate_creature;
    use crate::stats::{ActivationStats, NeuronStats, STATS_FORMAT_VERSION, SampleSpec};

    fn two_hidden() -> CreatureExport {
        two_hidden_with("IDENTITY")
    }

    /// [`two_hidden`] with both hidden neurons under `squash`. A hidden
    /// `IDENTITY` is a pass-through core splices out of any candidate it
    /// builds since neat-core 0.22.0 (Issue #221), so a test that needs the
    /// second neuron still standing after the first is cut asks for a squash
    /// the splice leaves in place.
    fn two_hidden_with(squash: &str) -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "h_a", 0.0, Some(squash)),
                neuron("hidden", "h_b", 0.0, Some(squash)),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_a", 1.0),
                synapse("input-0", "h_b", 1.0),
                synapse("h_a", "output-0", 1.0),
                synapse("h_b", "output-0", 1.0),
            ],
        )
    }

    fn stats_for(creature: &CreatureExport) -> ActivationStats {
        ActivationStats {
            format_version: STATS_FORMAT_VERSION,
            creature_checksum: "t".into(),
            corpus_identity: "c".into(),
            record_count: 1,
            corpus_record_count: 1,
            sample: SampleSpec::full(),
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
                .map(|(i, n)| NeuronStats {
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

    /// Restrict `sweep` to its hidden-neuron visits.
    ///
    /// Issue #135 mixed synapse visits into the same seeded pool. The tests
    /// that use this are about the **neuron** ladder — identity → merge →
    /// ablation → constant substitution — so they walk the neuron half of the
    /// permutation and leave the edge half to the synapse tests below. Nothing
    /// about the neuron visits themselves changed, which is what these
    /// unchanged assertions go on demonstrating.
    fn neuron_visits_only(sweep: &mut Sweep) {
        sweep.retain_neuron_visits();
    }

    /// Every edge visit on `creature`: one per distinct pair, and a bare deletion where eligible.
    fn expected_synapse_keys(creature: &CreatureExport) -> Vec<String> {
        // Each pair's compensated key, plus a bare deletion per eligible pair (#309).
        let mut keys = edge_visits(creature);
        keys.sort();
        keys.dedup();
        keys
    }

    #[test]
    fn fixed_seed_reproduces_visitation_order() {
        let creature = two_hidden();
        validate_creature(&creature).unwrap();
        let a = Sweep::new(&creature, 42);
        let b = Sweep::new(&creature, 42);
        assert_eq!(a.order, b.order);
        assert_eq!(a.permutation_identity, b.permutation_identity);
        let c = Sweep::new(&creature, 43);
        assert_ne!(a.order, c.order);
    }

    #[test]
    fn no_neuron_is_visited_twice_before_exhaustion() {
        let creature = two_hidden();
        let stats = stats_for(&creature);
        let mut sweep = Sweep::new(&creature, 7);
        let n = sweep.order.len();
        let mut seen = Vec::new();
        while !sweep.exhausted() {
            let (batch, skips) = sweep.fill_batch(&creature, &stats, 1);
            for s in skips {
                seen.push(s.uuid);
            }
            for c in batch {
                seen.push(c.uuid);
            }
        }
        assert_eq!(seen.len(), n);
        let mut uniq = seen.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), n);
        let (more, _) = sweep.fill_batch(&creature, &stats, 10);
        assert!(more.is_empty());
    }

    #[test]
    fn screen_scores_incumbent_and_candidates_in_one_cohort() {
        let creature = two_hidden();
        let stats = stats_for(&creature);
        let mut sweep = Sweep::new(&creature, 1);
        neuron_visits_only(&mut sweep);
        let (batch, skips) = sweep.fill_batch(&creature, &stats, 8);
        assert!(skips.is_empty(), "{skips:?}");
        assert_eq!(batch.len(), 2);

        let tmp = tempfile::tempdir().unwrap();
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.51),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let outcome = screen_batch(
            &SystemClock,
            &scorer,
            tmp.path(),
            &creature,
            batch,
            ScreenConfig {
                sample_rate: 0.05,
                sample_phase: 3,
                threshold: 0.0,
                ranked_threshold: 0.0,
                remaining_after: sweep.remaining(),
                dir: &tmp.path().join("screen"),
            },
        )
        .unwrap();
        assert_eq!(
            scorer.last_mode.get(),
            Some(ScorerMode::Sample {
                rate: 0.05,
                phase: 3
            })
        );
        let stems = scorer.last_stems.borrow().clone();
        assert!(stems.contains(&"baseline".into()));
        assert!(stems.iter().any(|s| s.starts_with('c')));
        assert_eq!(outcome.winners.len(), 2);
        assert!(outcome.losers.is_empty());
        assert!(!tmp.path().join("best.json").exists());
    }

    #[test]
    fn sample_losers_are_not_returned_as_winners() {
        let creature = two_hidden();
        let stats = stats_for(&creature);
        let mut sweep = Sweep::new(&creature, 9);
        neuron_visits_only(&mut sweep);
        let (batch, _) = sweep.fill_batch(&creature, &stats, 8);
        let tmp = tempfile::tempdir().unwrap();
        let scorer = ScriptedScorer {
            baseline_score: 0.80,
            candidate_score: Some(0.10),
            ..ScriptedScorer::ok(0.80, 0.20)
        };
        let outcome = screen_batch(
            &SystemClock,
            &scorer,
            tmp.path(),
            &creature,
            batch,
            ScreenConfig {
                sample_rate: 0.05,
                sample_phase: 0,
                threshold: 0.0,
                ranked_threshold: 0.0,
                remaining_after: 0,
                dir: &tmp.path().join("screen"),
            },
        )
        .unwrap();
        assert!(outcome.winners.is_empty());
        assert_eq!(outcome.losers.len(), 2);
        // Losers carry their kind so a screen record matches the verdict cache.
        let mut lost: Vec<&str> = outcome.losers.iter().map(|l| l.uuid.as_str()).collect();
        lost.sort_unstable();
        assert_eq!(lost, vec!["h_a", "h_b"]);
        assert!(
            outcome
                .losers
                .iter()
                .all(|l| l.kind == CandidateKind::Identity)
        );
        assert!(!tmp.path().join("best.json").exists());
    }

    #[test]
    fn prefer_moves_still_unvisited_uuids_to_the_front() {
        let creature = two_hidden();
        let mut sweep = Sweep::new(&creature, 1);
        let last = sweep.order.last().cloned().unwrap();
        sweep.prefer(std::slice::from_ref(&last));
        assert_eq!(sweep.order[sweep.next], last);
    }

    /// Stats that make `h_b` the flattest and quietest hidden neuron.
    fn skewed_stats(creature: &CreatureExport) -> ActivationStats {
        let mut stats = stats_for(creature);
        for n in &mut stats.neurons {
            let loud = n.uuid == "h_a";
            n.variance = if loud { 9.0 } else { 0.001 };
            n.mean_abs = if loud { 3.0 } else { 0.01 };
            n.max = if loud { 5.0 } else { 0.05 };
            n.min = -n.max;
        }
        stats
    }

    #[test]
    fn a_named_ordering_reprioritises_the_sweep_without_changing_what_is_tested() {
        let creature = two_hidden();
        let stats = skewed_stats(&creature);
        let seed = 5;
        let mut control = Sweep::with_ordering(&creature, &stats, seed, OrderingConfig::default());
        let mut ranked = Sweep::with_ordering(
            &creature,
            &stats,
            seed,
            OrderingConfig::new(Ordering::LowVariance),
        );
        // The strategies rank hidden neurons and only hidden neurons (#135), so
        // the ranking claim below is made over the neuron half of the walk.
        neuron_visits_only(&mut control);
        neuron_visits_only(&mut ranked);
        assert_eq!(ranked.ordering, Ordering::LowVariance);
        assert_eq!(
            ranked.order[0], "h_b",
            "flattest neuron must be tested first"
        );
        assert_ne!(
            control.permutation_identity, ranked.permutation_identity,
            "each ordering must have its own reproducible identity"
        );

        // Same neurons, same gates — only the visitation order moved.
        let mut control_set: Vec<String> = control.order.clone();
        let mut ranked_set: Vec<String> = ranked.order.clone();
        control_set.sort();
        ranked_set.sort();
        assert_eq!(control_set, ranked_set);

        let mut sweep = ranked;
        let (batch, skips) = sweep.fill_batch(&creature, &stats, 8);
        assert!(skips.is_empty(), "{skips:?}");
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].uuid, "h_b");
        for c in &batch {
            validate_creature(&c.creature).expect("ordering must not bypass creature.validate()");
        }
    }

    #[test]
    fn a_named_ordering_is_reproducible_for_a_fixed_seed() {
        let creature = two_hidden();
        let stats = skewed_stats(&creature);
        let cfg = OrderingConfig {
            strategy: Ordering::LowMeanAbs,
            random_quota: 0.25,
            priority: None,
        };
        let a = Sweep::with_ordering(&creature, &stats, 17, cfg);
        let b = Sweep::with_ordering(&creature, &stats, 17, cfg);
        assert_eq!(a.order, b.order);
        assert_eq!(a.permutation_identity, b.permutation_identity);
    }

    /// Six hidden neurons with deliberately different signals, so every
    /// [`Ordering`] strategy produces a distinct tail to partition.
    fn six_hidden() -> CreatureExport {
        let mut neurons: Vec<_> = (0..6)
            .map(|i| {
                let squash = if i % 2 == 0 { "IDENTITY" } else { "TANH" };
                neuron("hidden", &format!("h{i}"), 0.0, Some(squash))
            })
            .collect();
        neurons.push(neuron("output", "output-0", 0.0, Some("IDENTITY")));
        neurons.push(neuron("output", "output-1", 0.0, Some("IDENTITY")));
        let mut synapses = Vec::new();
        for i in 0..6 {
            let uuid = format!("h{i}");
            synapses.push(synapse("input-0", &uuid, 1.0));
            synapses.push(synapse(&uuid, "output-0", 0.5 + i as f64));
            if i % 3 == 0 {
                synapses.push(synapse(&uuid, "output-1", 1.0));
            }
        }
        creature(1, 2, neurons, synapses)
    }

    /// Statistics that rank the six hidden neurons differently on every signal.
    fn varied_stats(creature: &CreatureExport) -> ActivationStats {
        let mut stats = stats_for(creature);
        for (i, n) in stats.neurons.iter_mut().enumerate() {
            let k = (i + 1) as f64;
            n.variance = k * 0.5;
            n.std_dev = n.variance.sqrt();
            n.mean_abs = k * 0.1;
            n.max = k;
            n.min = -k;
        }
        stats
    }

    fn uuid_set(uuids: &[&str]) -> HashSet<String> {
        uuids.iter().map(|u| (*u).to_string()).collect()
    }

    fn uuid_list(uuids: &[&str]) -> Vec<String> {
        uuids.iter().map(|u| (*u).to_string()).collect()
    }

    fn every_ordering() -> Vec<OrderingConfig<'static>> {
        let mut cfgs = Vec::new();
        for strategy in Ordering::ALL {
            for random_quota in [0.0, 0.25, 0.5, 0.9] {
                cfgs.push(OrderingConfig {
                    strategy: *strategy,
                    random_quota,
                    priority: None,
                });
            }
        }
        cfgs
    }

    #[test]
    fn defer_visited_keeps_both_groups_in_order_and_is_a_permutation() {
        let creature = six_hidden();
        let mut sweep = Sweep::new(&creature, 3);
        let before = sweep.order.clone();
        sweep.next = 1;
        let visited: HashSet<String> = [before[0].clone(), before[2].clone(), before[4].clone()]
            .into_iter()
            .collect();
        let deferred = sweep.defer_visited(&visited);
        // `before[0]` is already behind `next`, so only two tail entries move.
        assert_eq!(deferred, 2);
        let mut expected = vec![before[0].clone()];
        expected.extend(
            before[1..]
                .iter()
                .filter(|u| !visited.contains(*u))
                .cloned(),
        );
        expected.extend(before[1..].iter().filter(|u| visited.contains(*u)).cloned());
        assert_eq!(sweep.order, expected);
        let mut a = sweep.order.clone();
        let mut b = before;
        a.sort();
        b.sort();
        assert_eq!(a, b, "a permutation, nothing dropped");
    }

    #[test]
    fn defer_visited_with_an_empty_set_leaves_the_order_unchanged() {
        let creature = six_hidden();
        let mut sweep = Sweep::new(&creature, 3);
        let before = sweep.order.clone();
        assert_eq!(sweep.defer_visited(&HashSet::new()), 0);
        assert_eq!(sweep.order, before);
    }

    #[test]
    fn defer_visited_leaves_already_visited_entries_untouched() {
        let creature = six_hidden();
        let mut sweep = Sweep::new(&creature, 3);
        let before = sweep.order.clone();
        sweep.next = 3;
        let visited: HashSet<String> = before.iter().cloned().collect();
        assert_eq!(sweep.defer_visited(&visited), before.len() - 3);
        assert_eq!(sweep.order, before, "an all-visited tail keeps its order");
        let visited: HashSet<String> = [before[1].clone()].into_iter().collect();
        assert_eq!(sweep.defer_visited(&visited), 0);
        assert_eq!(&sweep.order[..3], &before[..3]);
    }

    #[test]
    fn prefer_unchecked_is_a_permutation_under_every_ordering_and_quota() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        let screened = uuid_set(&["h1", "h3", "h5"]);
        let oldest = uuid_list(&["h5", "h1", "h3"]);
        // Every visit, not just every neuron: `prefer_unchecked` treats a
        // synapse key as an ordinary member of the walk (#135).
        let expected = {
            let mut u: Vec<String> = (0..6).map(|i| format!("h{i}")).collect();
            u.extend(expected_synapse_keys(&creature));
            u.sort();
            u
        };
        for cfg in every_ordering() {
            let mut sweep = Sweep::with_ordering(&creature, &stats, 3, cfg);
            assert!(!sweep.unchecked_first);
            sweep.prefer_unchecked(&screened, &oldest, &HashMap::new());
            assert!(sweep.unchecked_first);
            let mut got = sweep.order.clone();
            got.sort();
            assert_eq!(
                got, expected,
                "{} quota={} lost or duplicated a visit",
                cfg.strategy, cfg.random_quota
            );
        }
    }

    /// Assert `got` is block A reordered by the two-stream alternation (#316).
    ///
    /// Checked from literal properties rather than by re-running the blend:
    /// `got` is a permutation of `strategy_order`, slot 0 is the strategy's
    /// first visit, the even slots keep strategy order and the odd slots keep
    /// age order (no `last_seen`, so explore-key order).
    fn assert_alternates(strategy_order: &[String], got: &[String], seed: u64, what: &str) {
        let mut a = strategy_order.to_vec();
        let mut g = got.to_vec();
        a.sort();
        g.sort();
        assert_eq!(a, g, "{what}: block A must stay a permutation");
        if strategy_order.is_empty() {
            return;
        }
        assert_eq!(
            got[0], strategy_order[0],
            "{what}: slot 0 is the priority stream"
        );
        let strategy_rank: HashMap<&str, usize> = strategy_order
            .iter()
            .enumerate()
            .map(|(i, v)| (v.as_str(), i))
            .collect();
        let mut age = strategy_order.to_vec();
        age.sort_by_key(|v| (crate::ordering::explore_key(seed, v), v.clone()));
        let age_rank: HashMap<&str, usize> = age
            .iter()
            .enumerate()
            .map(|(i, v)| (v.as_str(), i))
            .collect();
        let even: Vec<usize> = got
            .iter()
            .step_by(2)
            .map(|v| strategy_rank[v.as_str()])
            .collect();
        let odd: Vec<usize> = got
            .iter()
            .skip(1)
            .step_by(2)
            .map(|v| age_rank[v.as_str()])
            .collect();
        assert!(
            even.windows(2).all(|w| w[0] < w[1]),
            "{what}: even slots must follow strategy order: {even:?}"
        );
        assert!(
            odd.windows(2).all(|w| w[0] < w[1]),
            "{what}: odd slots must follow age order: {odd:?}"
        );
    }

    #[test]
    fn unchecked_keep_strategy_order_and_screened_recycle_oldest_first() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        let screened = uuid_set(&["h1", "h3", "h5"]);
        let oldest = uuid_list(&["h5", "h1", "h3"]);
        for cfg in every_ordering() {
            let mut sweep = Sweep::with_ordering(&creature, &stats, 8, cfg);
            let before = sweep.order.clone();
            sweep.prefer_unchecked(&screened, &oldest, &HashMap::new());
            let block_a: Vec<String> = before
                .iter()
                .filter(|u| !screened.contains(*u))
                .cloned()
                .collect();
            // Issue #316: block A is no longer the strategy order alone; its
            // slots alternate the strategy stream and the age stream. The
            // block membership and the block B order are unchanged.
            assert_alternates(
                &block_a,
                &sweep.order[..block_a.len()],
                8,
                &format!("{} block A", cfg.strategy),
            );
            assert_eq!(
                &sweep.order[block_a.len()..],
                oldest.as_slice(),
                "block B must be oldest-screened first"
            );
        }
    }

    #[test]
    fn an_empty_screen_set_keeps_every_visit_and_alternates_the_two_streams() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        for cfg in every_ordering() {
            let mut sweep = Sweep::with_ordering(&creature, &stats, 21, cfg);
            let before = sweep.order.clone();
            sweep.prefer_unchecked(&HashSet::new(), &[], &HashMap::new());
            // Issue #316: a cold cache used to leave the order untouched; it now
            // interleaves the age stream, so only the permutation is invariant.
            assert_alternates(
                &before,
                &sweep.order,
                21,
                &format!("{} quota={}", cfg.strategy, cfg.random_quota),
            );
        }
    }

    /// Issue #316: exploration without unchecked-first needs no screen set and
    /// keeps every visit, alternating the incoming order with the age order.
    #[test]
    fn prefer_exploration_alternates_the_streams_and_keeps_every_visit() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        for cfg in every_ordering() {
            let mut sweep = Sweep::with_ordering(&creature, &stats, 21, cfg);
            let before = sweep.order.clone();
            sweep.prefer_exploration(&HashMap::new());
            assert!(!sweep.unchecked_first, "no screen record is read");
            assert_alternates(
                &before,
                &sweep.order,
                21,
                &format!("{} quota={}", cfg.strategy, cfg.random_quota),
            );
        }
        // Visits already made stay where they are.
        let mut sweep = Sweep::new(&creature, 4);
        let before = sweep.order.clone();
        sweep.next = 3;
        sweep.prefer_exploration(&HashMap::new());
        assert_eq!(&sweep.order[..3], &before[..3]);
        assert_alternates(&before[3..], &sweep.order[3..], 4, "unvisited tail");
    }

    #[test]
    fn old_epoch_history_orders_the_age_slots_but_never_suppresses_a_visit() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        let mut sweep = Sweep::with_ordering(&creature, &stats, 6, OrderingConfig::default());
        let everything = sweep.order.clone();
        let n = everything.len();
        assert!(n >= 9, "{everything:?}");
        // The strategy stream reaches the front of the walk first, so the three
        // visits at its far end can only be pulled forward by age.
        let (x, y, z) = (
            everything[n - 3].clone(),
            everything[n - 2].clone(),
            everything[n - 1].clone(),
        );
        // X was last seen long ago, Y recently, Z never; the rest more recently still.
        let mut last_seen: HashMap<String, u64> = everything[..n - 3]
            .iter()
            .map(|v| (v.clone(), 1_000_000))
            .collect();
        last_seen.insert(x.clone(), 10);
        last_seen.insert(y.clone(), 9_000);
        sweep.prefer_unchecked(&HashSet::new(), &[], &last_seen);
        // Slot 0 is the priority stream; the age slots are 1, 3, 5.
        assert_eq!(sweep.order[0], everything[0]);
        assert_eq!(
            [&sweep.order[1], &sweep.order[3], &sweep.order[5]],
            [&z, &x, &y],
            "age slots must run never-visited, oldest, then recent: {:?}",
            sweep.order
        );
        // Old-epoch history never drops a visit or moves it to block B.
        let mut got = sweep.order.clone();
        got.sort();
        let mut want = everything;
        want.sort();
        assert_eq!(got, want);
    }

    #[test]
    fn enumeration_order_does_not_change_the_sweep_or_its_identity() {
        let forward = six_hidden();
        let mut reversed = forward.clone();
        reversed.neurons.reverse();
        reversed.synapses.reverse();
        let stats = varied_stats(&forward);
        for cfg in every_ordering() {
            let a = Sweep::with_ordering(&forward, &stats, 31, cfg);
            let b = Sweep::with_ordering(&reversed, &stats, 31, cfg);
            assert_eq!(
                a.order, b.order,
                "{} quota={}",
                cfg.strategy, cfg.random_quota
            );
            assert_eq!(a.permutation_identity, b.permutation_identity);
        }
    }

    /// `order` with every visit not in `keep` dropped, relative order kept.
    fn survivors(order: &[String], keep: &[String]) -> Vec<String> {
        order.iter().filter(|v| keep.contains(v)).cloned().collect()
    }

    /// `creature` without hidden neuron `uuid` and every edge touching it.
    fn without_neuron(creature: &CreatureExport, uuid: &str) -> CreatureExport {
        let mut out = creature.clone();
        out.neurons.retain(|n| n.uuid != uuid);
        out.synapses
            .retain(|s| s.from_uuid != uuid && s.to_uuid != uuid);
        out
    }

    /// `creature` without the one edge `from → to`.
    fn without_edge(creature: &CreatureExport, from: &str, to: &str) -> CreatureExport {
        let mut out = creature.clone();
        out.synapses
            .retain(|s| !(s.from_uuid == from && s.to_uuid == to));
        out
    }

    /// Issue #316: under the default random ordering, with nothing ranked and no
    /// history, removing an unrelated neuron or edge never reorders the
    /// surviving visits of the walk the run uses, across both kinds. Before
    /// the fix the count-based neuron/synapse interleave moved them.
    #[test]
    fn an_unrelated_topology_edit_never_reorders_the_surviving_walk() {
        let full = six_hidden();
        let stats = ActivationStats::empty();
        for seed in 0..40u64 {
            let before = Sweep::with_ordering(&full, &stats, seed, OrderingConfig::default());
            for edited in [
                without_neuron(&full, "h4"),
                without_edge(&full, "h3", "output-1"),
                without_edge(&full, "input-0", "h1"),
            ] {
                let after = Sweep::with_ordering(&edited, &stats, seed, OrderingConfig::default());
                assert_eq!(
                    survivors(&before.order, &after.order),
                    after.order,
                    "seed {seed}: the surviving visits kept their relative order"
                );
                // With no screen history the unchecked-first layer keeps it too.
                let mut a = before.clone();
                let mut b = after.clone();
                a.prefer_unchecked(&HashSet::new(), &[], &HashMap::new());
                b.prefer_unchecked(&HashSet::new(), &[], &HashMap::new());
                assert_eq!(survivors(&a.order, &b.order), b.order, "seed {seed}");
                assert_eq!(a.order, before.order, "seed {seed}: no history, no reorder");
            }
        }
    }

    /// Issue #316: with ranked edges present, the ranked prefix is priority and
    /// keeps its own order, and the unbiased visits of both kinds — every
    /// hidden neuron and unranked edge — still keep theirs after an unrelated
    /// edit, because they share one explore-key stream.
    #[test]
    fn an_unrelated_edit_keeps_the_unbiased_visits_in_key_order_beside_ranked_edges() {
        let full = six_hidden();
        let stats = varied_stats(&full);
        let (ranked, _) = crate::ordering::synapse_order_parts(&full, &stats, 0);
        assert!(!ranked.is_empty(), "the fixture ranks some edges");
        for seed in 0..40u64 {
            let before = Sweep::with_ordering(&full, &stats, seed, OrderingConfig::default());
            let edited = without_edge(&full, "input-0", "h1");
            let after = Sweep::with_ordering(&edited, &stats, seed, OrderingConfig::default());
            let (ranked_after, rest_after) =
                crate::ordering::synapse_order_parts(&edited, &stats, seed);
            let is_ranked = |v: &String| ranked_after.contains(v);
            let unbiased_after: Vec<String> = after
                .order
                .iter()
                .filter(|v| !is_ranked(v))
                .cloned()
                .collect();
            assert_eq!(
                survivors(&before.order, &unbiased_after),
                unbiased_after,
                "seed {seed}: unbiased survivors kept their relative order"
            );
            let mut by_key = unbiased_after.clone();
            by_key.sort_by_cached_key(|v| (explore_key(seed, v), v.clone()));
            assert_eq!(
                unbiased_after, by_key,
                "seed {seed}: one key order, both kinds"
            );
            assert!(rest_after.iter().all(|k| unbiased_after.contains(k)));
            let ranked_in_walk: Vec<String> = after
                .order
                .iter()
                .filter(|v| is_ranked(v))
                .cloned()
                .collect();
            assert_eq!(
                ranked_in_walk, ranked_after,
                "seed {seed}: ranked prefix order"
            );
        }
    }

    #[test]
    fn the_same_inputs_reproduce_the_same_coverage_driven_order() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        let screened = uuid_set(&["h0", "h4"]);
        let oldest = uuid_list(&["h4", "h0"]);
        let cfg = OrderingConfig {
            strategy: Ordering::LowMeanAbs,
            random_quota: 0.3,
            priority: None,
        };
        let mut a = Sweep::with_ordering(&creature, &stats, 17, cfg);
        let mut b = Sweep::with_ordering(&creature, &stats, 17, cfg);
        a.prefer_unchecked(&screened, &oldest, &HashMap::new());
        b.prefer_unchecked(&screened, &oldest, &HashMap::new());
        assert_eq!(a.order, b.order);
        assert_eq!(a.permutation_identity, b.permutation_identity);
    }

    #[test]
    fn the_permutation_identity_predates_the_coverage_reorder() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        let cfg = OrderingConfig::new(Ordering::LowVariance);
        let mut sweep = Sweep::with_ordering(&creature, &stats, 4, cfg);
        let identity = sweep.permutation_identity.clone();
        // Over the neuron half, so "the reorder moved the tail" stays a claim
        // about the ranking rather than about whichever visit the mix put
        // first (#135).
        neuron_visits_only(&mut sweep);
        sweep.prefer_unchecked(
            &uuid_set(&["h0", "h1"]),
            &uuid_list(&["h1", "h0"]),
            &HashMap::new(),
        );
        assert_ne!(
            sweep.order[0], "h0",
            "the reorder must actually move the tail"
        );
        assert_eq!(
            sweep.permutation_identity, identity,
            "#11 strategy comparisons hash the pre-reorder order"
        );
        assert_eq!(
            identity,
            Sweep::with_ordering(&creature, &stats, 4, cfg).permutation_identity
        );
    }

    #[test]
    fn a_fully_screened_creature_still_visits_every_neuron() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        let all: Vec<&str> = ["h0", "h1", "h2", "h3", "h4", "h5"].into();
        let mut sweep = Sweep::new(&creature, 5);
        neuron_visits_only(&mut sweep);
        sweep.prefer_unchecked(&uuid_set(&all), &uuid_list(&all), &HashMap::new());
        assert_eq!(
            sweep.order,
            uuid_list(&all),
            "block A is empty, so the stalest-first recycle order is the sweep"
        );
        let mut visited = 0;
        while !sweep.exhausted() {
            let (batch, skips) = sweep.fill_batch(&creature, &stats, 2);
            assert!(
                !batch.is_empty() || !skips.is_empty(),
                "recycling must never starve a run"
            );
            visited += batch.len() + skips.len();
        }
        assert_eq!(visited, 6);
    }

    #[test]
    fn already_visited_uuids_are_left_alone() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        let mut sweep = Sweep::new(&creature, 12);
        let (batch, skips) = sweep.fill_batch(&creature, &stats, 2);
        assert_eq!(batch.len() + skips.len(), sweep.next);
        let visited: Vec<String> = sweep.order[..sweep.next].to_vec();
        let screened = uuid_set(&visited.iter().map(String::as_str).collect::<Vec<_>>());
        sweep.prefer_unchecked(&screened, &visited, &HashMap::new());
        assert_eq!(
            sweep.order[..sweep.next],
            visited[..],
            "the visited prefix must not move"
        );
        assert!(
            sweep.order[sweep.next..]
                .iter()
                .all(|u| !screened.contains(u)),
            "already-visited UUIDs must not be re-queued into the tail"
        );
    }

    #[test]
    fn fill_batch_skips_known_failures() {
        let creature = two_hidden();
        let stats = stats_for(&creature);
        let mut sweep = Sweep::new(&creature, 9);
        let blocked = sweep.order[0].clone();
        let avoid = HashSet::from([blocked.clone()]);
        let (batch, skips) =
            sweep.fill_batch_avoiding(&creature, &stats, MergeIndex::empty(), 8, &avoid);
        assert!(batch.iter().all(|c| c.uuid != blocked));
        assert!(
            skips
                .iter()
                .any(|s| s.uuid == blocked && s.reason == "known-failure"),
            "{skips:?}"
        );
    }

    /// Two hidden TANH neurons computing exactly the same function, plus one
    /// that does not. Only the twins are a merge candidate.
    fn twins_and_a_stranger() -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "h_a", 0.25, Some("TANH")),
                neuron("hidden", "h_b", 0.25, Some("TANH")),
                neuron("hidden", "h_odd", -1.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_a", 1.5),
                synapse("input-0", "h_b", 1.5),
                synapse("input-0", "h_odd", -0.2),
                synapse("h_a", "output-0", 2.0),
                synapse("h_b", "output-0", -0.75),
                synapse("h_odd", "output-0", 1.0),
            ],
        )
    }

    /// Statistics whose probe vectors make `h_a` and `h_b` exact duplicates.
    fn twin_stats(creature: &CreatureExport) -> ActivationStats {
        let twin: Vec<f32> = (0..32).map(|i| ((i % 11) as f32) - 5.0).collect();
        let odd: Vec<f32> = (0..32).map(|i| ((i % 7) as f32) - 3.0).collect();
        let mut stats = stats_for(creature);
        stats.probes = vec![
            crate::stats::NeuronProbes {
                uuid: "h_a".into(),
                values: twin.clone(),
            },
            crate::stats::NeuronProbes {
                uuid: "h_b".into(),
                values: twin,
            },
            crate::stats::NeuronProbes {
                uuid: "h_odd".into(),
                values: odd,
            },
        ];
        stats
    }

    /// Issue #109: a duplicated neuron the activation rankings cannot tell
    /// apart is proposed as a merge, and the candidate names its survivor.
    #[test]
    fn a_correlated_pair_is_proposed_as_a_merge_naming_its_survivor() {
        let creature = twins_and_a_stranger();
        validate_creature(&creature).unwrap();
        let stats = twin_stats(&creature);
        let merges =
            crate::signature::discover(&stats, crate::signature::DiscoveryConfig::default());
        assert!(!merges.is_empty(), "{:?}", merges.report());

        let mut sweep = Sweep::new(&creature, 3);
        neuron_visits_only(&mut sweep);
        let (batch, skips) =
            sweep.fill_batch_avoiding(&creature, &stats, &merges, 8, &HashSet::new());
        assert!(skips.is_empty(), "{skips:?}");
        let merged: Vec<&SweepCandidate> = batch
            .iter()
            .filter(|c| c.kind == CandidateKind::Merge)
            .collect();
        assert!(!merged.is_empty(), "no merge proposed: {batch:?}");
        for c in &merged {
            let survivor = c
                .merged_with
                .as_deref()
                .expect("a merge names its survivor");
            assert_ne!(survivor, c.uuid);
            assert!(["h_a", "h_b"].contains(&survivor), "{survivor}");
            assert!(c.creature.neurons.iter().all(|n| n.uuid != c.uuid));
            validate_creature(&c.creature).expect("a merge must not bypass validate()");
        }
        // The uncorrelated neuron takes the ordinary path and carries no pair.
        let odd = batch.iter().find(|c| c.uuid == "h_odd").expect("h_odd");
        assert_ne!(odd.kind, CandidateKind::Merge);
        assert!(odd.merged_with.is_none());
    }

    /// Issue #109: replay rebuilds a recorded verdict as the transform it was
    /// judged as. An index restricted to the uuids the cache recorded as merges
    /// re-derives a merge for those and the ordinary transform for the rest,
    /// so an accepted ablation cannot come back as a merge.
    #[test]
    fn a_restricted_index_re_derives_a_merge_only_for_the_uuids_it_names() {
        let creature = twins_and_a_stranger();
        let stats = twin_stats(&creature);
        let merges =
            crate::signature::discover(&stats, crate::signature::DiscoveryConfig::default());
        assert!(
            !merges.for_removed("h_a").is_empty() && !merges.for_removed("h_b").is_empty(),
            "both directions are proposed before the restriction"
        );

        let only_b = merges.restricted_to(&HashSet::from(["h_b".to_string()]));
        assert!(only_b.for_removed("h_a").is_empty());
        assert_eq!(
            only_b.report(),
            merges.report(),
            "the restriction re-runs no discovery, so its report is unchanged"
        );

        let as_merge = propose(&creature, &stats, &only_b, "h_b").unwrap();
        assert_eq!(as_merge.kind, CandidateKind::Merge);
        assert_eq!(as_merge.merged_with.as_deref(), Some("h_a"));

        let as_before = propose(&creature, &stats, &only_b, "h_a").unwrap();
        assert_ne!(
            as_before.kind,
            CandidateKind::Merge,
            "a uuid the cache did not record as a merge must not re-derive one"
        );
        assert!(as_before.merged_with.is_none());
    }

    /// The same sweep with no merge index is the control it always was.
    #[test]
    fn without_a_merge_index_no_candidate_is_a_merge() {
        let creature = twins_and_a_stranger();
        let stats = twin_stats(&creature);
        let mut sweep = Sweep::new(&creature, 3);
        let (batch, _) = sweep.fill_batch(&creature, &stats, 8);
        assert!(batch.iter().all(|c| c.kind != CandidateKind::Merge));
        assert!(batch.iter().all(|c| c.merged_with.is_none()));
    }

    /// `creature` serialised with a GRQ-style tag on every hidden neuron.
    fn tagged_json(creature: &CreatureExport) -> String {
        let mut value: serde_json::Value =
            serde_json::from_str(&creature_to_json(creature).unwrap()).unwrap();
        for n in value["neurons"].as_array_mut().unwrap() {
            if n["type"] == "hidden" {
                n.as_object_mut().unwrap().insert(
                    "tags".into(),
                    serde_json::json!([{"name": "discovered", "value": "ReLU6"}]),
                );
            }
        }
        serde_json::to_string(&value).unwrap()
    }

    /// The inverse of the removed `fill_batch_skips_tagged_neurons_as_tagged`:
    /// a tag records where a neuron came from, it does not exempt it (#63).
    #[test]
    fn every_hidden_neuron_is_a_candidate_even_when_all_are_tagged() {
        let json = tagged_json(&two_hidden());
        let meta = crate::tags::CreatureMeta::from_json(&json);
        assert_eq!(
            meta.neuron_tags.len(),
            2,
            "fixture must tag every hidden neuron: {:?}",
            meta.neuron_tags
        );
        let creature = neat_core::parse_creature_json(&json).unwrap();
        let stats = stats_for(&creature);
        let mut sweep = Sweep::new(&creature, 9);
        neuron_visits_only(&mut sweep);
        let (batch, skips) =
            sweep.fill_batch_avoiding(&creature, &stats, MergeIndex::empty(), 8, &HashSet::new());
        assert!(skips.is_empty(), "a tag must not skip a neuron: {skips:?}");
        let mut proposed: Vec<&str> = batch.iter().map(|c| c.uuid.as_str()).collect();
        proposed.sort_unstable();
        assert_eq!(proposed, vec!["h_a", "h_b"]);
    }

    #[test]
    fn output_neurons_are_never_proposed() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        let outputs: Vec<&str> = creature
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "output")
            .map(|n| n.uuid.as_str())
            .collect();
        assert_eq!(outputs, vec!["output-0", "output-1"]);
        let mut sweep = Sweep::new(&creature, 4);
        neuron_visits_only(&mut sweep);
        let mut visited = Vec::new();
        while !sweep.exhausted() {
            let (batch, skips) = sweep.fill_batch(&creature, &stats, 2);
            visited.extend(batch.into_iter().map(|c| c.uuid));
            visited.extend(skips.into_iter().map(|s| s.uuid));
        }
        assert_eq!(visited.len(), 6, "only the hidden neurons are visited");
        assert!(
            !visited.iter().any(|u| outputs.contains(&u.as_str())),
            "an output neuron must never be proposed: {visited:?}"
        );
    }

    // ---------------------------------------------------------------------
    // Synapse visits (Issue #135)
    // ---------------------------------------------------------------------

    /// `stats_for`, plus a measured mean for every input wire.
    ///
    /// Without it an `input-N` source resolves to nothing and every edge out of
    /// an input is a blocked visit — correct, and tested below, but not what
    /// the mixed-pool tests are about.
    fn stats_with_inputs(creature: &CreatureExport) -> ActivationStats {
        let mut stats = stats_for(creature);
        stats.inputs = (0..creature.input)
            .map(|i| NeuronStats {
                uuid: format!("input-{i}"),
                neuron_index: i,
                count: 1,
                mean: 0.5,
                variance: 0.0,
                std_dev: 0.0,
                mean_abs: 0.5,
                min: 0.5,
                max: 0.5,
            })
            .collect();
        stats
    }

    /// A `condition` edge into an `IF` neuron — a typed pair that must fail closed.
    fn typed_edge_creature() -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "h_cond", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_if", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_cond", 1.0),
                crate::fixtures::typed_synapse("h_cond", "h_if", 1.0, "condition"),
                crate::fixtures::typed_synapse("input-0", "h_if", 1.0, "positive"),
                crate::fixtures::typed_synapse("input-0", "h_if", -1.0, "negative"),
                synapse("h_if", "output-0", 1.0),
            ],
        )
    }

    /// An ordinary edge into a `MAXIMUM` neuron — no bias can stand in for it.
    fn aggregate_target_creature() -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "h_src", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_max", 0.0, Some("MAXIMUM")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_src", 1.0),
                synapse("input-0", "h_max", 1.0),
                synapse("h_src", "h_max", 1.0),
                synapse("h_max", "output-0", 1.0),
            ],
        )
    }

    /// A visit key round-trips, and nothing that is not one parses as one.
    #[test]
    fn a_synapse_visit_key_round_trips_and_never_collides_with_a_neuron_uuid() {
        for (from, to) in [
            ("h_a", "output-0"),
            ("input-0", "h_b"),
            ("6f709b1c-3180-f8b0-0000-000000000001", "output-11"),
        ] {
            let key = synapse_key(from, to);
            assert_eq!(parse_synapse_key(&key), Some((from, to)));
            assert_ne!(key, from, "a key is never one of its endpoints");
            assert_ne!(key, to);
        }
        // Distinct pairs never share a key, in either direction.
        assert_ne!(synapse_key("h_a", "h_b"), synapse_key("h_b", "h_a"));
        assert_ne!(synapse_key("a", "bc"), synapse_key("ab", "c"));
        // Nothing a neuron UUID can be parses as an edge.
        for not_a_key in [
            "h_a",
            "input-0",
            "output-0",
            SYNAPSE_KEY_TAG,
            "synapse:h_a:output-0",
            &format!("{SYNAPSE_KEY_TAG}{SYNAPSE_KEY_SEPARATOR}h_a"),
            &format!("{SYNAPSE_KEY_TAG}{SYNAPSE_KEY_SEPARATOR}{SYNAPSE_KEY_SEPARATOR}output-0"),
            &synapse_key("h_a", &synapse_key("h_b", "h_c")),
        ] {
            assert_eq!(parse_synapse_key(not_a_key), None, "{not_a_key:?}");
        }
    }

    /// Issue #135: the walk is every hidden neuron **and** every synapse, once.
    #[test]
    fn every_hidden_neuron_and_every_synapse_is_visited_exactly_once() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        for cfg in every_ordering() {
            let sweep = Sweep::with_ordering(&creature, &stats, 11, cfg);
            let mut got = sweep.order.clone();
            let unique = {
                let mut u = got.clone();
                u.sort();
                u.dedup();
                u.len()
            };
            assert_eq!(unique, got.len(), "a visit must not repeat");
            got.retain(|v| parse_synapse_key(v).is_some());
            got.sort();
            assert_eq!(
                got,
                expected_synapse_keys(&creature),
                "{} quota={} lost a synapse visit",
                cfg.strategy,
                cfg.random_quota
            );
            let neurons = sweep.order.len() - got.len();
            assert_eq!(neurons, 6, "every hidden neuron is still visited");
        }
    }

    /// A typed pair is a visit, not a filtered-out edge: it is walked and it
    /// fails closed, because a blocked visit is still coverage.
    #[test]
    fn a_typed_synapse_enters_the_pool_rather_than_being_filtered_out() {
        let creature = typed_edge_creature();
        validate_creature(&creature).unwrap();
        let sweep = Sweep::new(&creature, 2);
        assert!(
            sweep.order.contains(&synapse_key("h_cond", "h_if")),
            "{:?}",
            sweep.order
        );
        // One key per pair, even though `input-0`→`h_if` carries two roles.
        assert_eq!(
            sweep
                .order
                .iter()
                .filter(|v| **v == synapse_key("input-0", "h_if"))
                .count(),
            1
        );
    }

    /// Issue #135: same creature, stats and seed — same mixed order and
    /// identity; a different seed changes both.
    #[test]
    fn the_seed_alone_decides_the_mixed_order_and_its_identity() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        let cfg = OrderingConfig {
            strategy: Ordering::LowMeanAbs,
            random_quota: 0.25,
            priority: None,
        };
        let a = Sweep::with_ordering(&creature, &stats, 17, cfg);
        let b = Sweep::with_ordering(&creature, &stats, 17, cfg);
        assert_eq!(a.order, b.order);
        assert_eq!(a.permutation_identity, b.permutation_identity);
        assert!(a.order.iter().any(|v| parse_synapse_key(v).is_some()));

        let other = Sweep::with_ordering(&creature, &stats, 18, cfg);
        assert_ne!(a.order, other.order);
        assert_ne!(a.permutation_identity, other.permutation_identity);
    }

    /// The identity covers the **whole** ordered visit list: moving one visit
    /// changes it, so a run stays reconstructable from the hash it recorded.
    #[test]
    fn the_permutation_identity_covers_every_visit_including_the_synapses() {
        let creature = two_hidden();
        let stats = stats_with_inputs(&creature);
        let sweep = Sweep::with_ordering(&creature, &stats, 6, OrderingConfig::default());
        let ident = sweep.permutation_identity.clone();

        let mut fewer = creature.clone();
        fewer
            .synapses
            .retain(|s| s.to_uuid != "output-0" || s.from_uuid != "h_b");
        let dropped = Sweep::with_ordering(&fewer, &stats, 6, OrderingConfig::default());
        assert_ne!(
            ident, dropped.permutation_identity,
            "dropping a synapse visit must change the identity"
        );
    }

    /// Issue #135: one batch holds neuron **and** synapse candidates, and every
    /// one of them is a creature `validate()` accepts.
    #[test]
    fn fill_batch_returns_a_mixed_batch_of_valid_candidates() {
        let creature = two_hidden();
        validate_creature(&creature).unwrap();
        let stats = stats_with_inputs(&creature);
        let mut sweep = Sweep::new(&creature, 4);
        let visits = sweep.order.len();
        let (batch, skips) = sweep.fill_batch_avoiding(
            &creature,
            &stats,
            MergeIndex::empty(),
            visits,
            &HashSet::new(),
        );
        assert_eq!(batch.len() + skips.len(), visits, "every visit advances");
        assert!(
            batch.iter().any(|c| c.kind == CandidateKind::Synapse),
            "no synapse candidate: {batch:?}"
        );
        assert!(
            batch.iter().any(|c| c.kind != CandidateKind::Synapse),
            "no neuron candidate: {batch:?}"
        );
        for c in &batch {
            validate_creature(&c.creature)
                .expect("a synapse candidate must not bypass creature.validate()");
            assert_eq!(c.members.first(), Some(&c.uuid), "members head the uuid");
            assert!(!c.members.is_empty());
        }
    }

    /// Edge provenance travels with the candidate, and with nothing else.
    #[test]
    fn only_a_synapse_candidate_carries_and_serialises_its_edge() {
        let creature = two_hidden();
        let stats = stats_with_inputs(&creature);
        let mut sweep = Sweep::new(&creature, 4);
        let visits = sweep.order.len();
        let (batch, _) = sweep.fill_batch_avoiding(
            &creature,
            &stats,
            MergeIndex::empty(),
            visits,
            &HashSet::new(),
        );
        let mut saw_synapse = false;
        for c in &batch {
            let json: serde_json::Value = serde_json::to_value(c).unwrap();
            if c.kind == CandidateKind::Synapse {
                saw_synapse = true;
                let (from, to) = parse_synapse_key(&c.uuid).expect("a synapse names its edge");
                assert_eq!(c.from_uuid.as_deref(), Some(from));
                assert_eq!(c.to_uuid.as_deref(), Some(to));
                let weight = c.weight.expect("a synapse carries its weight");
                let carried = creature
                    .synapses
                    .iter()
                    .find(|s| s.from_uuid == from && s.to_uuid == to)
                    .expect("the edge is on the incumbent")
                    .weight;
                assert_eq!(weight, carried);
                assert_eq!(json["fromUuid"], from);
                assert_eq!(json["toUuid"], to);
                assert_eq!(json["weight"], serde_json::json!(weight));
            } else {
                assert!(c.from_uuid.is_none() && c.to_uuid.is_none() && c.weight.is_none());
                assert!(json.get("fromUuid").is_none(), "{json}");
                assert!(json.get("toUuid").is_none(), "{json}");
                assert!(json.get("weight").is_none(), "{json}");
            }
        }
        assert!(saw_synapse, "{batch:?}");
    }

    /// Issue #135: a visit that proposes nothing still advances the walk, with
    /// the reason code the refusal maps to.
    ///
    /// Since Issue #199 an unmeasured source is not one of those visits — it is
    /// a candidate, asserted by
    /// [`an_unmeasured_edge_is_a_screened_candidate_named_no_statistics`]. What
    /// is left here is the refusal core itself reports.
    #[test]
    fn a_synapse_visit_that_proposes_nothing_is_skipped_with_its_reason() {
        let creature = two_hidden();
        let stats = stats_for(&creature);

        // An edge the incumbent does not carry names no structure to cut. The
        // sweep never asks for one, so a request that does is a defect to
        // report rather than a topology category (Issue #192).
        let blocked = propose(
            &creature,
            &stats,
            MergeIndex::empty(),
            &synapse_key("h_a", "h_b"),
        )
        .unwrap_err();
        assert_eq!(blocked.reason, BlockedReason::Other, "{blocked}");
    }

    /// The edge visits Issue #133 failed closed on are candidates the shared
    /// engine builds (Issue #182): a typed role into an `IF` is rewritten, and
    /// an aggregate target is left named on the core report rather than
    /// refused. Both still face the screen and the scorer.
    #[test]
    fn a_typed_role_and_an_aggregate_target_are_edge_candidates_now() {
        let typed = typed_edge_creature();
        let typed_stats = stats_with_inputs(&typed);
        let proposed = propose(
            &typed,
            &typed_stats,
            MergeIndex::empty(),
            &synapse_key("h_cond", "h_if"),
        )
        .expect("a typed role is cut, not refused");
        assert_eq!(proposed.kind, CandidateKind::Synapse);
        crate::incumbent::validate_creature(&proposed.creature).unwrap();

        let aggregate = aggregate_target_creature();
        validate_creature(&aggregate).unwrap();
        let aggregate_stats = stats_with_inputs(&aggregate);
        let proposed = propose(
            &aggregate,
            &aggregate_stats,
            MergeIndex::empty(),
            &synapse_key("h_src", "h_max"),
        )
        .expect("an aggregate target loses the term rather than refusing it");
        let detail = proposed.prune.expect("the core report travels with it");
        assert_eq!(detail.uncompensated.len(), 1, "{detail:?}");
        assert_eq!(detail.uncompensated[0].target_uuid, "h_max");
    }

    /// Issue #199: an edge whose source no finite statistic covers is handed
    /// to core with **no** statistics rather than blocked. Core prunes it
    /// uncompensated, names the target it could not compensate under
    /// `no-statistics`, and the candidate is screened like any other.
    #[test]
    fn an_unmeasured_edge_is_a_screened_candidate_named_no_statistics() {
        let creature = two_hidden();
        // No input statistics, so `input-0` resolves to no fold value at all.
        let stats = stats_for(&creature);
        assert!(
            crate::stats::source_value(&creature, &stats, "input-0").is_none(),
            "the fixture must leave the source unmeasured"
        );

        let proposed = propose(
            &creature,
            &stats,
            MergeIndex::empty(),
            &synapse_key("input-0", "h_a"),
        )
        .expect("an unmeasured source prunes uncompensated rather than blocking");
        assert_eq!(proposed.kind, CandidateKind::Synapse);
        validate_creature(&proposed.creature).unwrap();

        let detail = proposed.prune.expect("the core report travels with it");
        assert_eq!(
            detail.transform_class,
            crate::ablation::TransformClass::Approximate,
            "{detail:?}"
        );
        let named = detail
            .uncompensated
            .iter()
            .find(|u| u.target_uuid == "h_a")
            .unwrap_or_else(|| panic!("the target is named: {detail:?}"));
        assert_eq!(named.reason, "no-statistics");
    }

    /// A frozen neuron is the creature's own structure (Issue #328). Both the
    /// prune and the constant substitution refuse to remove it, so the visit is
    /// blocked as `frozen` rather than as a validation failure. Unmarked, the
    /// same visit is a candidate.
    #[test]
    fn a_frozen_hidden_neuron_is_blocked_as_frozen_not_as_a_validation_failure() {
        let mut creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_t", 0.0, Some("TANH")),
                neuron("hidden", "h_keep", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_t", 1.0),
                synapse("h_t", "output-0", 1.0),
                synapse("input-0", "h_keep", 1.0),
                synapse("h_keep", "output-0", 1.0),
            ],
        );
        creature
            .neurons
            .iter_mut()
            .find(|n| n.uuid == "h_t")
            .unwrap()
            .frozen = Some(true);
        validate_creature(&creature).unwrap();
        let stats = stats_with_inputs(&creature);
        assert!(
            stats.by_uuid("h_t").is_some(),
            "the substitution rung needs a measured mean"
        );

        let blocked = propose(&creature, &stats, MergeIndex::empty(), "h_t")
            .expect_err("a frozen neuron is not proposed");
        assert_eq!(blocked.reason, BlockedReason::Frozen, "{blocked}");

        creature
            .neurons
            .iter_mut()
            .find(|n| n.uuid == "h_t")
            .unwrap()
            .frozen = None;
        let proposed = propose(&creature, &stats, MergeIndex::empty(), "h_t")
            .expect("the unmarked neuron is a candidate");
        validate_creature(&proposed.creature).unwrap();
    }

    /// Issue #199: the same for a hidden neuron. `h_t` is `TANH`, so there is
    /// no exact collapse to take, `MergeIndex::empty()` offers no partner, and
    /// the constant-substitution rung needs a mean it does not have — every
    /// rung the ladder has is exhausted, and the visit is still a candidate.
    #[test]
    fn an_unmeasured_hidden_neuron_is_a_screened_candidate_named_no_statistics() {
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_t", 0.0, Some("TANH")),
                neuron("hidden", "h_keep", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_t", 1.0),
                synapse("h_t", "output-0", 1.0),
                synapse("input-0", "h_keep", 1.0),
                synapse("h_keep", "output-0", 1.0),
            ],
        );
        validate_creature(&creature).unwrap();
        let mut stats = stats_with_inputs(&creature);
        stats.neurons.retain(|n| n.uuid != "h_t");
        assert!(
            stats.by_uuid("h_t").is_none(),
            "the fixture leaves it unmeasured"
        );

        let proposed = propose(&creature, &stats, MergeIndex::empty(), "h_t")
            .expect("an unmeasured hidden neuron prunes uncompensated rather than blocking");
        assert_eq!(proposed.kind, CandidateKind::Ablation);
        validate_creature(&proposed.creature).unwrap();
        assert!(
            proposed.creature.neurons.iter().all(|n| n.uuid != "h_t"),
            "the neuron is gone: {:?}",
            proposed.creature.neurons
        );

        let detail = proposed.prune.expect("the core report travels with it");
        assert_eq!(
            detail.transform_class,
            crate::ablation::TransformClass::Approximate,
            "{detail:?}"
        );
        let named = detail
            .uncompensated
            .iter()
            .find(|u| u.target_uuid == "output-0")
            .unwrap_or_else(|| panic!("the target is named: {detail:?}"));
        assert_eq!(named.reason, "no-statistics");
    }

    /// A measured mean that is not a finite number is no statistic at all, and
    /// a neuron visit treats it exactly as the edge ladder's resolver does —
    /// as absent (Issue #199). One corrupt measurement must not block a neuron
    /// visit while the edge out of the same neuron prunes uncompensated.
    #[test]
    fn a_non_finite_measured_mean_is_treated_as_no_statistic_at_all() {
        let identity = two_hidden();
        let mut stats = stats_with_inputs(&identity);
        for n in &mut stats.neurons {
            if n.uuid == "h_a" {
                n.mean = f64::NAN;
            }
        }
        // `h_a` is IDENTITY here, so the exact collapse would take it before
        // the statistic ever mattered; the edge out of it is the visit that
        // reads the corrupt mean.
        let edge = propose(
            &identity,
            &stats,
            MergeIndex::empty(),
            &synapse_key("h_a", "output-0"),
        )
        .expect("a corrupt source mean prunes uncompensated, as an absent one does");
        validate_creature(&edge.creature).unwrap();

        // And the neuron visit reaches the same verdict rather than the
        // opposite one: `h_t` is TANH, so no collapse rung intercepts it.
        let tanh = creature(
            1,
            1,
            vec![
                neuron("hidden", "h_t", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h_t", 1.0),
                synapse("h_t", "output-0", 1.0),
            ],
        );
        let mut stats = stats_with_inputs(&tanh);
        for n in &mut stats.neurons {
            n.mean = f64::NAN;
        }
        let proposed = propose(&tanh, &stats, MergeIndex::empty(), "h_t")
            .expect("a corrupt mean is absent, not a block");
        assert_eq!(proposed.kind, CandidateKind::Ablation);
        let detail = proposed.prune.expect("the core report travels with it");
        assert_eq!(
            detail.uncompensated[0].reason, "no-statistics",
            "{detail:?}"
        );
    }

    /// Issue #199: a group member the scan never measured no longer blocks the
    /// whole group — it is cut carrying no statistic, like a lone neuron.
    #[test]
    fn an_unmeasured_group_member_no_longer_blocks_the_group() {
        // `TANH`, so cutting `h_a` does not splice `h_b` away before the group
        // reaches it: the unmeasured member must be cut *by the group*.
        let creature = two_hidden_with("TANH");
        let mut stats = stats_with_inputs(&creature);
        stats.neurons.retain(|n| n.uuid != "h_b");
        assert!(stats.by_uuid("h_a").is_some() && stats.by_uuid("h_b").is_none());

        let built = propose_group(&creature, &stats, &["h_a".into(), "h_b".into()])
            .expect("an unmeasured member is cut, not a block");
        validate_creature(&built.creature).unwrap();
        for uuid in ["h_a", "h_b"] {
            assert!(
                built.creature.neurons.iter().all(|n| n.uuid != uuid),
                "{uuid} must be gone: {:?}",
                built.creature.neurons
            );
        }
        assert!(
            built
                .detail
                .uncompensated
                .iter()
                .any(|u| u.reason == "no-statistics"),
            "the unmeasured member is named: {:?}",
            built.detail
        );
    }

    /// A hidden neuron the incumbent carries is always a pruning target, so
    /// `unsafe-topology` is never what stops a visit to one (Issue #192) — and
    /// since Issue #199 nothing else stops it either.
    ///
    /// `h_cond` is IDENTITY with a `condition` edge out of it, which the exact
    /// collapse refuses as [`CollapseSkip::TypedSynapse`]. Before #192 that
    /// structural refusal was the visit's reason; between #192 and #199 the
    /// absent statistic was. Neither blocks now: the collapse rung is skipped,
    /// the merge rung finds no partner, and the shared engine takes the neuron
    /// carrying no statistic at all.
    #[test]
    fn an_unmeasured_identity_with_a_typed_edge_is_not_unsafe_topology() {
        let creature = typed_edge_creature();
        let mut stats = stats_with_inputs(&creature);
        stats.neurons.retain(|n| n.uuid != "h_cond");
        let proposed = propose(&creature, &stats, MergeIndex::empty(), "h_cond")
            .expect("an unmeasured hidden neuron is prunable through core");
        assert_eq!(proposed.kind, CandidateKind::Ablation);
        crate::incumbent::validate_creature(&proposed.creature).unwrap();
        assert!(
            proposed.creature.neurons.iter().all(|n| n.uuid != "h_cond"),
            "the neuron is gone: {:?}",
            proposed.creature.neurons
        );

        // Measured, the same neuron is an ordinary candidate.
        let stats = stats_with_inputs(&creature);
        let proposed = propose(&creature, &stats, MergeIndex::empty(), "h_cond")
            .expect("a measured hidden neuron is prunable");
        crate::incumbent::validate_creature(&proposed.creature).unwrap();
    }

    /// Every visit advances the walk exactly once, whatever it produced.
    ///
    /// Issue #199 turned the unmeasured half of this fixture from refusals into
    /// candidates, so the property under test is the walk itself rather than
    /// the skips: a batch and its skips together account for every visit, and
    /// no visit is made twice.
    /// `CandidateKind::ALL` must carry every variant, or the Issue #202 gate
    /// silently stops requiring a kind it has never heard of.
    ///
    /// The match below is **exhaustive**, so a seventh variant cannot be added
    /// to the enum without being named here, and naming it here is what forces
    /// it into `ALL` — the length assertion fails otherwise.
    #[test]
    fn every_candidate_kind_is_named_in_all_with_its_label() {
        for kind in CandidateKind::ALL {
            let label = match kind {
                CandidateKind::Identity => "identity",
                CandidateKind::Ablation => "ablation",
                CandidateKind::Constant => "constant",
                CandidateKind::Group => "group",
                CandidateKind::Merge => "merge",
                CandidateKind::Synapse => "synapse",
            };
            assert_eq!(crate::learnings::kind_label(kind), label);
        }
        assert_eq!(
            CandidateKind::ALL.len(),
            6,
            "a new candidate kind must be added to ALL"
        );
    }

    #[test]
    fn a_creature_whose_edges_are_all_unmeasured_still_advances_visit_by_visit() {
        let creature = two_hidden();
        // No input means: every `input-N`→hidden edge is an unmeasured visit.
        let stats = stats_for(&creature);
        let mut sweep = Sweep::new(&creature, 8);
        let visits = sweep.order.len();
        let mut seen = Vec::new();
        while !sweep.exhausted() {
            let (batch, skips) = sweep.fill_batch(&creature, &stats, 1);
            assert!(!batch.is_empty() || !skips.is_empty());
            seen.extend(batch.into_iter().map(|c| c.uuid));
            seen.extend(skips.into_iter().map(|s| s.uuid));
        }
        assert_eq!(seen.len(), visits);
        let mut unique = seen.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), visits, "no visit is made twice");
    }

    /// Issue #136: a standing full-corpus rejection of an edge cut reaches the
    /// avoid set and the sweep skips that visit as a known failure, rather than
    /// re-proposing a cut the fleet has already scored and judged.
    #[test]
    fn a_known_failing_synapse_visit_is_skipped_not_re_proposed() {
        use crate::learnings::{Learning, Outcome, ReplayConfig, known_failures};
        let creature = two_hidden();
        let stats = stats_with_inputs(&creature);
        let key = synapse_key("h_a", "output-0");
        let known = vec![Learning {
            version: 1,
            uuid: key.clone(),
            kind: "synapse".into(),
            outcome: Outcome::Rejected,
            unix_secs: 10,
            host: "t".into(),
            full_delta: None,
            scan_block_records: None,
            group: None,
        }];
        let avoid = known_failures(&known, &creature, ReplayConfig::default(), 20, 1e-6);
        assert!(avoid.contains(&key), "{avoid:?}");

        let mut sweep = Sweep::with_ordering(&creature, &stats, 4, OrderingConfig::default());
        let mut skipped = None;
        while !sweep.exhausted() && skipped.is_none() {
            let (_, skips) =
                sweep.fill_batch_avoiding(&creature, &stats, MergeIndex::empty(), 1, &avoid);
            skipped = skips.into_iter().find(|s| s.uuid == key);
        }
        let skipped = skipped.expect("the known-failing synapse visit is reached and skipped");
        assert_eq!(skipped.reason, KNOWN_FAILURE_REASON);
        assert_eq!(skipped.blocked, None, "a judged cut is not blocked");
    }

    /// Presence is about the visit, not its shape: a neuron UUID, an edge the
    /// creature carries, and nothing else (Issue #136).
    #[test]
    fn present_visits_covers_neurons_and_edges_and_nothing_else() {
        let creature = two_hidden();
        let present = present_visits(&creature);
        assert!(present.contains("h_a"));
        assert!(present.contains(&synapse_key("h_a", "output-0")));
        assert!(!present.contains(&synapse_key("h_b", "h_a")));
        assert_eq!(
            present.len(),
            creature.neurons.len() + creature.synapses.len()
        );
        for visit in Sweep::new(&creature, 2).order {
            assert!(visit_present(&creature, &visit), "{visit}");
        }
        assert!(!visit_present(&creature, &synapse_key("h_b", "h_a")));
        assert!(!visit_present(&creature, "nope"));
    }

    /// Selection treats a synapse key as an ordinary member of the walk.
    #[test]
    fn prefer_and_prefer_unchecked_move_synapse_visits_like_any_other() {
        let creature = two_hidden();
        let stats = stats_with_inputs(&creature);
        let mut sweep = Sweep::with_ordering(&creature, &stats, 3, OrderingConfig::default());
        let key = sweep
            .order
            .iter()
            .rev()
            .find(|v| parse_synapse_key(v).is_some())
            .cloned()
            .expect("the walk holds a synapse visit");
        assert_eq!(sweep.prefer(std::slice::from_ref(&key)), 1);
        assert_eq!(sweep.order[sweep.next], key);

        let before = sweep.order.clone();
        sweep.prefer_unchecked(
            &HashSet::from([key.clone()]),
            std::slice::from_ref(&key),
            &HashMap::new(),
        );
        assert_eq!(
            sweep.order.last(),
            Some(&key),
            "a screened synapse visit defers like a screened neuron"
        );
        let (mut got, mut expected) = (sweep.order.clone(), before);
        got.sort();
        expected.sort();
        assert_eq!(got, expected, "the reorder must stay a permutation");
    }

    /// The mix has no fixed shape: which stream leads, and where the edges
    /// land, moves with the seed. Without the phase the first slot went to a
    /// synapse for every seed, so the top-ranked hidden neuron (#107) could
    /// never be visited first.
    #[test]
    fn the_seed_moves_the_shape_of_the_mix_not_just_the_order_within_it() {
        let creature = six_hidden();
        let stats = varied_stats(&creature);
        let cfg = OrderingConfig::new(Ordering::LowVariance);
        let shapes: HashSet<Vec<bool>> = (0..64u64)
            .map(|seed| {
                Sweep::with_ordering(&creature, &stats, seed, cfg)
                    .order
                    .iter()
                    .map(|v| parse_synapse_key(v).is_some())
                    .collect()
            })
            .collect();
        assert!(
            shapes.len() > 1,
            "the neuron/synapse pattern must depend on the seed"
        );
        assert!(
            (0..64u64).any(|seed| {
                let sweep = Sweep::with_ordering(&creature, &stats, seed, cfg);
                parse_synapse_key(&sweep.order[0]).is_none()
            }),
            "a hidden neuron must be able to be the first visit"
        );
        assert!(
            (0..64u64).any(|seed| {
                let sweep = Sweep::with_ordering(&creature, &stats, seed, cfg);
                parse_synapse_key(&sweep.order[0]).is_some()
            }),
            "a synapse must be able to be the first visit"
        );
        // Still a permutation, whatever shape the seed picked.
        for seed in 0..64u64 {
            let mut got = Sweep::with_ordering(&creature, &stats, seed, cfg).order;
            let len = got.len();
            got.sort();
            got.dedup();
            assert_eq!(got.len(), len, "seed {seed} lost or duplicated a visit");
        }
    }

    /// One empty stream is the whole walk — the case a creature with no
    /// synapses (or none but synapses) takes.
    #[test]
    fn an_empty_stream_leaves_the_other_one_untouched() {
        let neurons = uuid_list(&["h0", "h1", "h2"]);
        let synapses = vec![synapse_key("h0", "output-0")];
        assert_eq!(
            interleave_visits(neurons.clone(), Vec::new(), 0.4),
            neurons,
            "no synapses means the neuron ranking is the walk"
        );
        assert_eq!(
            interleave_visits(Vec::new(), synapses.clone(), 0.4),
            synapses,
            "no hidden neurons means the edges are the walk"
        );
        assert!(interleave_visits(Vec::new(), Vec::new(), 0.4).is_empty());
        // And with both, nothing is lost whatever the phase.
        for phase in [0.0, 0.25, 0.5, 0.99] {
            let mut got = interleave_visits(neurons.clone(), synapses.clone(), phase);
            assert_eq!(got.len(), 4, "phase {phase}");
            got.sort();
            let mut expected: Vec<String> = neurons.iter().chain(&synapses).cloned().collect();
            expected.sort();
            assert_eq!(got, expected, "phase {phase}");
        }
    }

    /// Issue #133 refused an `input-N`-sourced edge because an input is not a
    /// listed neuron to fold through; Issue #182 cuts it, because the shared
    /// engine names an edge by its `(from, to, role)` triple and an
    /// observation-incident edge is an ordinary candidate. The commonest edge
    /// on a real creature, so the capability is pinned here.
    #[test]
    fn an_input_sourced_edge_resolves_a_value_and_is_cut() {
        let creature = two_hidden();
        let stats = stats_with_inputs(&creature);
        assert!(
            crate::stats::source_value(&creature, &stats, "input-0").is_some(),
            "the fixture must measure the input, or this tests the wrong path"
        );
        let proposed = propose(
            &creature,
            &stats,
            MergeIndex::empty(),
            &synapse_key("input-0", "h_a"),
        )
        .expect("an observation-incident edge is a candidate");
        assert_eq!(proposed.kind, CandidateKind::Synapse);
        assert_eq!(proposed.from_uuid.as_deref(), Some("input-0"));
        let detail = proposed.prune.expect("the core report travels with it");
        assert_eq!(detail.removed_synapses.len(), 1, "{detail:?}");
        assert_eq!(detail.removed_synapses[0].from_uuid, "input-0");
        // And it is a *visit*: the walk offers it, rather than filtering it out.
        let mut sweep = Sweep::new(&creature, 4);
        let visits = sweep.order.len();
        let (batch, skips) = sweep.fill_batch(&creature, &stats, visits);
        assert_eq!(batch.len() + skips.len(), visits);
        assert!(
            batch
                .iter()
                .any(|c| c.uuid == synapse_key("input-0", "h_a")),
            "{skips:?}"
        );
    }

    /// A neuron whose uuid happens to look like a visit key is still a neuron:
    /// the incumbent's own neuron list decides, not the shape of the string.
    #[test]
    fn a_neuron_named_like_a_visit_key_takes_the_neuron_ladder() {
        let impostor = synapse_key("h_a", "output-0");
        let creature = creature(
            1,
            1,
            vec![
                neuron("hidden", &impostor, 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", &impostor, 1.0),
                synapse(&impostor, "output-0", 1.0),
            ],
        );
        validate_creature(&creature).unwrap();
        let stats = stats_with_inputs(&creature);
        let proposed = propose(&creature, &stats, MergeIndex::empty(), &impostor)
            .expect("the impostor takes the neuron ladder");
        assert_ne!(proposed.kind, CandidateKind::Synapse);
        assert!(proposed.from_uuid.is_none() && proposed.to_uuid.is_none());
    }

    /// Issue #135: the label the verdict cache stores for an edge cut.
    #[test]
    fn a_synapse_candidate_is_labelled_synapse() {
        assert_eq!(
            crate::learnings::kind_label(CandidateKind::Synapse),
            "synapse"
        );
    }

    // ---------------------------------------------------------------------
    // Ranked single-synapse edges (Issue #308)
    // ---------------------------------------------------------------------

    /// `h1`..`h3` (TANH) feed `d` (TANH) through untyped 0.5 edges, each source
    /// spanning a range of 1.0: every `hN → d` edge is a ranked edge.
    fn ranked_creature() -> (CreatureExport, ActivationStats) {
        let creature = creature(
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
        let mut stats = stats_for(&creature);
        for n in &mut stats.neurons {
            n.min = -0.5;
            n.max = 0.5;
        }
        (creature, stats)
    }

    /// A sweep that visits exactly `order`, from the start.
    fn walk(creature: &CreatureExport, order: &[String]) -> Sweep {
        let mut sweep = Sweep::new(creature, 1);
        sweep.order = order.to_vec();
        sweep.next = 0;
        sweep
    }

    #[test]
    fn a_candidate_carries_the_range_product_only_for_a_ranked_edge() {
        let (creature, stats) = ranked_creature();
        let edge = synapse_key("h1", "d");
        let order = vec![edge.clone(), "h2".to_string(), synapse_key("input-0", "h1")];
        let avoid = HashSet::new();
        let mut sweep = walk(&creature, &order);
        let (first, skips) =
            sweep.fill_batch_ranked_alone(&creature, &stats, MergeIndex::empty(), 8, &avoid);
        assert!(skips.is_empty(), "{skips:?}");
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].uuid, edge);
        assert_eq!(first[0].range_product, Some(0.5));
        let (rest, skips) =
            sweep.fill_batch_ranked_alone(&creature, &stats, MergeIndex::empty(), 8, &avoid);
        assert!(skips.is_empty(), "{skips:?}");
        // `h1` has a fan of one, so its input edge is not ranked.
        assert_eq!(rest.len(), 2);
        assert!(rest.iter().all(|c| c.range_product.is_none()), "{rest:?}");
    }

    /// The coverage tail's fill (Issue #308): it full-scores nothing, so it
    /// ranks nothing and batches exactly as it did before ranking existed.
    #[test]
    fn the_plain_fill_tags_no_candidate_as_a_ranked_edge() {
        let (creature, stats) = ranked_creature();
        let edge = synapse_key("h1", "d");
        let order = vec![edge.clone(), "h2".to_string(), synapse_key("input-0", "h1")];
        let (batch, skips) = walk(&creature, &order).fill_batch(&creature, &stats, 8);
        assert!(skips.is_empty(), "{skips:?}");
        assert_eq!(batch.len(), 3, "the edge is batched with the rest");
        assert!(batch.iter().all(|c| c.range_product.is_none()), "{batch:?}");
    }

    #[test]
    fn a_ranked_edge_is_never_batched_with_another_candidate() {
        let (creature, stats) = ranked_creature();
        let edge = synapse_key("h1", "d");
        let order = vec!["h2".to_string(), edge.clone(), "h3".to_string()];
        let mut sweep = walk(&creature, &order);
        let avoid = HashSet::new();

        let (first, _) =
            sweep.fill_batch_ranked_alone(&creature, &stats, MergeIndex::empty(), 8, &avoid);
        assert_eq!(
            first.iter().map(|c| c.uuid.as_str()).collect::<Vec<_>>(),
            ["h2"]
        );
        assert_eq!(sweep.next, 1, "the ranked visit is not consumed");

        let (second, _) =
            sweep.fill_batch_ranked_alone(&creature, &stats, MergeIndex::empty(), 8, &avoid);
        assert_eq!(
            second.iter().map(|c| c.uuid.as_str()).collect::<Vec<_>>(),
            [edge.as_str()]
        );
        assert_eq!(second[0].stem, "c000");
        assert_eq!(sweep.next, 2);

        let (third, _) =
            sweep.fill_batch_ranked_alone(&creature, &stats, MergeIndex::empty(), 8, &avoid);
        assert_eq!(
            third.iter().map(|c| c.uuid.as_str()).collect::<Vec<_>>(),
            ["h3"]
        );
        assert!(sweep.exhausted());
    }

    #[test]
    fn a_ranked_edge_at_the_head_is_a_batch_of_one_while_the_plain_fill_batches_all() {
        let (creature, stats) = ranked_creature();
        let order = vec![
            synapse_key("h1", "d"),
            "h2".to_string(),
            synapse_key("h3", "d"),
        ];
        let avoid = HashSet::new();
        let (alone, _) = walk(&creature, &order).fill_batch_ranked_alone(
            &creature,
            &stats,
            MergeIndex::empty(),
            8,
            &avoid,
        );
        assert_eq!(alone.len(), 1);
        assert_eq!(alone[0].uuid, order[0]);

        let (together, _) = walk(&creature, &order).fill_batch_avoiding(
            &creature,
            &stats,
            MergeIndex::empty(),
            8,
            &avoid,
        );
        assert_eq!(
            together.iter().map(|c| c.uuid.clone()).collect::<Vec<_>>(),
            order
        );
    }

    #[test]
    fn a_blocked_ranked_visit_files_its_skip_and_the_walk_continues() {
        let (creature, stats) = ranked_creature();
        let edge = synapse_key("h1", "d");
        let order = vec![edge.clone(), "h2".to_string()];
        let avoid: HashSet<String> = std::iter::once(edge.clone()).collect();
        let mut sweep = walk(&creature, &order);
        let (batch, skips) =
            sweep.fill_batch_ranked_alone(&creature, &stats, MergeIndex::empty(), 8, &avoid);
        assert_eq!(skips.len(), 1);
        assert_eq!(skips[0].uuid, edge);
        assert_eq!(
            batch.iter().map(|c| c.uuid.as_str()).collect::<Vec<_>>(),
            ["h2"]
        );
    }

    /// Screens one ranked and one unranked candidate at the sampled gap `gap`.
    fn screen_at(gap: f64, ranked: bool) -> ScreenOutcome {
        let (creature, stats) = ranked_creature();
        let order = vec![synapse_key("h1", "d")];
        let (mut batch, _) = walk(&creature, &order).fill_batch_ranked_alone(
            &creature,
            &stats,
            MergeIndex::empty(),
            1,
            &HashSet::new(),
        );
        if !ranked {
            batch[0].range_product = None;
        }
        let tmp = tempfile::tempdir().unwrap();
        let scorer = ScriptedScorer {
            baseline_score: 0.50,
            candidate_score: Some(0.50 + gap),
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        screen_batch(
            &SystemClock,
            &scorer,
            tmp.path(),
            &creature,
            batch,
            ScreenConfig {
                sample_rate: 0.05,
                sample_phase: 0,
                threshold: 0.0,
                ranked_threshold: -0.01,
                remaining_after: 0,
                dir: &tmp.path().join("screen"),
            },
        )
        .unwrap()
    }

    #[test]
    fn the_screen_rejects_a_ranked_edge_only_when_clearly_worse() {
        let near = screen_at(-0.005, true);
        assert_eq!(
            near.winners.len(),
            1,
            "a small sampled loss is not a verdict"
        );
        assert!(near.losers.is_empty());

        let far = screen_at(-0.02, true);
        assert!(far.winners.is_empty());
        assert_eq!(far.losers.len(), 1);
        assert_eq!(far.losers[0].reason, ScreenRejection::ClearlyWorse);

        let plain = screen_at(-0.005, false);
        assert!(plain.winners.is_empty());
        assert_eq!(plain.losers[0].reason, ScreenRejection::BelowThreshold);
    }

    // ---------------------------------------------------------------------
    // Bare single-synapse deletion (Issue #309)
    // ---------------------------------------------------------------------

    /// `src` (fan-out 2) and `h2` (fan-out 1) feed `d` beside `input-0`, so
    /// `d` has a fan of three; `with_h2 = false` leaves it a fan of two.
    fn bare_creature(squash: &str, with_h2: bool) -> (CreatureExport, ActivationStats) {
        let mut neurons = vec![neuron("hidden", "src", 0.1, Some("TANH"))];
        if with_h2 {
            neurons.push(neuron("hidden", "h2", 0.2, Some("TANH")));
        }
        neurons.push(neuron("hidden", "d", 0.3, Some(squash)));
        let mut synapses = vec![
            synapse("input-0", "src", 1.0),
            synapse("input-0", "d", 0.8),
            synapse("src", "d", 0.5),
            synapse("src", "output-0", 0.3),
            synapse("d", "output-0", 1.0),
        ];
        if with_h2 {
            synapses.push(synapse("input-0", "h2", 1.0));
            synapses.push(synapse("h2", "d", 0.5));
        }
        neurons.push(neuron("output", "output-0", 0.4, Some("IDENTITY")));
        let creature = creature(1, 1, neurons, synapses);
        let mut stats = stats_with_inputs(&creature);
        for n in &mut stats.neurons {
            n.mean = 0.4;
            n.min = -0.5;
            n.max = 0.5;
        }
        (creature, stats)
    }

    fn bias_in(creature: &CreatureExport, uuid: &str) -> f64 {
        creature
            .neurons
            .iter()
            .find(|n| n.uuid == uuid)
            .unwrap()
            .bias
    }

    #[test]
    fn a_bare_deletion_key_round_trips_and_is_told_apart() {
        let bare = bare_deletion_key("a", "b");
        assert_eq!(parse_synapse_key(&bare), Some(("a", "b")));
        assert!(is_bare_deletion_key(&bare));
        assert!(!is_bare_deletion_key(&synapse_key("a", "b")));
        assert_ne!(bare, synapse_key("a", "b"));
        assert_eq!(parse_synapse_key(&synapse_key("a", "b")), Some(("a", "b")));
        let sep = SYNAPSE_KEY_SEPARATOR;
        for malformed in [
            format!("synapse{sep}a{sep}b{sep}other"),
            format!("synapse{sep}a{sep}b{sep}bare{sep}bare"),
            format!("synapse{sep}a{sep}{sep}bare"),
            format!("synapse{sep}{sep}b{sep}bare"),
            format!("synapse{sep}a{sep}bare"),
            "bare".to_string(),
        ] {
            assert!(!is_bare_deletion_key(&malformed), "{malformed:?}");
        }
        // A neuron called `bare` is an ordinary edge endpoint, not a bare key.
        assert_eq!(
            parse_synapse_key(&format!("synapse{sep}a{sep}bare")),
            Some(("a", "bare"))
        );
        assert_eq!(
            parse_synapse_key(&format!("synapse{sep}a{sep}b{sep}other")),
            None
        );
    }

    #[test]
    fn proposing_the_bare_key_keeps_the_bias_while_the_compensated_key_moves_it() {
        let (creature, stats) = bare_creature("TANH", true);
        let bare = propose(
            &creature,
            &stats,
            MergeIndex::empty(),
            &bare_deletion_key("src", "d"),
        )
        .unwrap();
        assert_eq!(bare.kind, CandidateKind::Synapse);
        assert_eq!(bare.from_uuid.as_deref(), Some("src"));
        assert_eq!(bare.to_uuid.as_deref(), Some("d"));
        assert_eq!(bare.weight, Some(0.5));
        assert_eq!(bare.creature.neurons.len(), creature.neurons.len());
        assert_eq!(bare.creature.synapses.len(), creature.synapses.len() - 1);
        for n in &creature.neurons {
            assert_eq!(bias_in(&bare.creature, &n.uuid), n.bias, "{}", n.uuid);
        }

        let folded = propose(
            &creature,
            &stats,
            MergeIndex::empty(),
            &synapse_key("src", "d"),
        )
        .unwrap();
        assert_ne!(bias_in(&folded.creature, "d"), bias_in(&creature, "d"));
    }

    #[test]
    fn a_bare_key_on_an_ineligible_pair_is_blocked() {
        let blocked = |creature: &CreatureExport, stats: &ActivationStats, from: &str, to: &str| {
            propose(
                creature,
                stats,
                MergeIndex::empty(),
                &bare_deletion_key(from, to),
            )
            .unwrap_err()
        };
        for squash in ["STEP", "BIPOLAR", "MINIMUM", "MAXIMUM"] {
            let (creature, stats) = bare_creature(squash, true);
            let b = blocked(&creature, &stats, "src", "d");
            assert_eq!(b.reason, BlockedReason::Other, "{squash}: {b}");
        }
        let typed = typed_edge_creature();
        let typed_stats = stats_with_inputs(&typed);
        let b = blocked(&typed, &typed_stats, "h_cond", "h_if");
        assert_eq!(b.reason, BlockedReason::Other, "{b}");

        // The last two inward synapses of `d`.
        let (creature, stats) = bare_creature("TANH", false);
        let b = blocked(&creature, &stats, "src", "d");
        assert_eq!(b.reason, BlockedReason::Other, "{b}");

        // `h2` carries only this outgoing edge: cutting it would remove a neuron.
        let (creature, stats) = bare_creature("TANH", true);
        let b = blocked(&creature, &stats, "h2", "d");
        assert_eq!(b.reason, BlockedReason::Other, "{b}");
        assert!(b.detail.contains("h2"), "{b}");
    }

    #[test]
    fn an_eligible_pair_yields_both_visits_and_each_ineligible_shape_only_the_compensated_one() {
        let (creature, _) = bare_creature("TANH", true);
        let visits = edge_visits(&creature);
        let comp = synapse_key("src", "d");
        let bare = bare_deletion_key("src", "d");
        let at = visits.iter().position(|v| *v == comp).unwrap();
        assert_eq!(visits[at + 1], bare, "the bare visit follows its pair");
        assert!(visits.contains(&bare_deletion_key("input-0", "d")));
        // `h2` is the only source of its edge, and `d`'s other edges are not.
        assert!(visits.contains(&synapse_key("h2", "d")));
        assert!(!visits.contains(&bare_deletion_key("h2", "d")));
        let present = present_visits(&creature);
        assert!(present.contains(&comp) && present.contains(&bare));
        assert!(visit_present(&creature, &bare));
        assert!(!visit_present(&creature, &bare_deletion_key("h2", "d")));
        assert!(visit_present(&creature, &synapse_key("h2", "d")));

        for squash in ["STEP", "BIPOLAR", "MINIMUM", "MAXIMUM"] {
            let (c, _) = bare_creature(squash, true);
            let v = edge_visits(&c);
            assert!(v.contains(&synapse_key("src", "d")), "{squash}");
            assert!(
                !v.iter().any(|k| is_bare_deletion_key(k)),
                "{squash}: {v:?}"
            );
        }
        let (fan_two, _) = bare_creature("TANH", false);
        assert!(!edge_visits(&fan_two).contains(&bare_deletion_key("src", "d")));
        let typed = typed_edge_creature();
        assert!(!edge_visits(&typed).iter().any(|k| is_bare_deletion_key(k)));
        assert!(!present_visits(&typed).contains(&bare_deletion_key("h_cond", "h_if")));
    }

    #[test]
    fn a_verdict_avoided_for_the_compensated_key_does_not_hide_the_bare_key() {
        let (creature, stats) = bare_creature("TANH", true);
        let comp = synapse_key("src", "d");
        let bare = bare_deletion_key("src", "d");
        let avoid: HashSet<String> = [comp.clone()].into_iter().collect();
        let mut sweep = walk(&creature, &[comp.clone(), bare.clone()]);
        let (batch, skips) =
            sweep.fill_batch_avoiding(&creature, &stats, MergeIndex::empty(), 8, &avoid);
        assert_eq!(
            batch.iter().map(|c| c.uuid.as_str()).collect::<Vec<_>>(),
            [bare.as_str()]
        );
        assert_eq!(skips.len(), 1, "{skips:?}");
    }

    #[test]
    fn a_ranked_bare_candidate_carries_its_pairs_range_product_and_is_batched_alone() {
        let (creature, stats) = bare_creature("TANH", true);
        let comp = synapse_key("src", "d");
        let bare = bare_deletion_key("src", "d");
        // |0.5| x a range of 1.0.
        let mut sweep = walk(&creature, &[bare.clone(), comp.clone()]);
        let avoid = HashSet::new();
        let (first, _) =
            sweep.fill_batch_ranked_alone(&creature, &stats, MergeIndex::empty(), 8, &avoid);
        assert_eq!(first.len(), 1, "{first:?}");
        assert_eq!(first[0].uuid, bare);
        assert_eq!(first[0].range_product, Some(0.5));
        let (second, _) =
            sweep.fill_batch_ranked_alone(&creature, &stats, MergeIndex::empty(), 8, &avoid);
        assert_eq!(second[0].uuid, comp);
        assert_eq!(second[0].range_product, Some(0.5));
    }
    /// An input is never removed and validation asks nothing of its outgoing
    /// edges, so an input whose only outgoing edge feeds a smooth fan-3 target
    /// still gets the bare visit (Issue #309). A constant source does not: core
    /// folds its fixed value even with no statistics.
    #[test]
    fn an_inputs_only_outgoing_edge_gets_a_bare_visit_and_a_constants_does_not() {
        let (mut creature, _) = bare_creature("TANH", true);
        creature.input = 2;
        creature.synapses.push(synapse("input-1", "d", 0.7));
        let stats = stats_with_inputs(&creature);
        let bare = bare_deletion_key("input-1", "d");
        assert!(edge_visits(&creature).contains(&bare));
        assert!(present_visits(&creature).contains(&bare));
        assert!(visit_present(&creature, &bare));

        let built = propose(&creature, &stats, MergeIndex::empty(), &bare).unwrap();
        assert_eq!(built.kind, CandidateKind::Synapse);
        assert_eq!(built.creature.input, 2, "the input stays");
        assert_eq!(built.creature.synapses.len(), creature.synapses.len() - 1);
        assert!(
            !built
                .creature
                .synapses
                .iter()
                .any(|s| s.from_uuid == "input-1")
        );
        for n in &creature.neurons {
            assert_eq!(bias_in(&built.creature, &n.uuid), n.bias, "{}", n.uuid);
        }

        let (mut with_constant, _) = bare_creature("TANH", true);
        with_constant
            .neurons
            .insert(0, neuron("constant", "c0", 1.0, None));
        with_constant.synapses.push(synapse("c0", "d", 0.6));
        with_constant.synapses.push(synapse("c0", "output-0", 0.1));
        let constant_bare = bare_deletion_key("c0", "d");
        assert!(!edge_visits(&with_constant).contains(&constant_bare));
        assert!(edge_visits(&with_constant).contains(&synapse_key("c0", "d")));
    }
}
